import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import dill
import numpy as np


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
TRAJECTRON_ROOT = os.path.join(PROJECT_ROOT, 'trajectron')
if TRAJECTRON_ROOT not in sys.path:
    sys.path.insert(0, TRAJECTRON_ROOT)

from model.dataset.preprocessing import _node_cached_polygon_optional  # noqa: E402


OUTPUT_DIR = 'results/semantic_rule_calibration'
DEFAULT_SPLITS = {
    'train': 'nuScenes_train_mini_full_semantic_polygon_ped_lane_cached.pkl',
    'val': 'nuScenes_val_mini_full_semantic_polygon_ped_lane_cached.pkl',
    'test': 'nuScenes_test_mini_full_semantic_polygon_ped_lane_cached.pkl',
}

FEATURE_COLUMNS = [
    'scene_id',
    'node_id',
    'node_type',
    'timestep',
    'original_semantic_score',
    'semantic_score',
    'semantic_score_polygon_cached',
    'vehicle_outside_drivable_ratio',
    'vehicle_off_lane_aux_ratio',
    'vehicle_lane_aux_valid',
    'vehicle_inside_drivable',
    'vehicle_on_lane',
    'ped_invalid_buffered_ratio',
    'ped_on_vehicle_area',
    'ped_on_ped_area_buffered',
    'ped_on_ped_area',
    'ped_on_walkway',
    'ped_unknown_area',
    'valid_count',
    'fallback_reason',
    'semantic_rule_source',
]


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def load_env(path):
    with open(path, 'rb') as f:
        try:
            return dill.load(f)
        except (TypeError, UnicodeDecodeError):
            f.seek(0)
            return dill.load(f, encoding='latin1')


def finite_float(value):
    if value in (None, ''):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def ratio(cached, numerator_key, valid_key='valid', denominator_key=None):
    if not isinstance(cached, dict):
        return None
    numerator = cached.get(numerator_key)
    if numerator is None:
        return None
    numerator = np.asarray(numerator, dtype=bool)
    valid = cached.get(valid_key)
    if valid is None:
        return None
    valid = np.asarray(valid, dtype=bool)
    if numerator.shape[0] != valid.shape[0]:
        return None
    if denominator_key is not None:
        denom = cached.get(denominator_key)
        if denom is None:
            return None
        denom = np.asarray(denom, dtype=bool)
        if denom.shape[0] != valid.shape[0]:
            return None
        denom_mask = denom & valid
    else:
        denom_mask = valid
    denom_count = int(np.sum(denom_mask))
    if denom_count <= 0:
        return None
    return float(np.sum(numerator & denom_mask) / denom_count)


def valid_count(cached):
    valid = cached.get('valid') if isinstance(cached, dict) else None
    if valid is None:
        return None
    return int(np.sum(np.asarray(valid, dtype=bool)))


def semantic_score_from_window(cached, node_type):
    if not isinstance(cached, dict):
        return None
    ntype = str(node_type).upper()
    count = valid_count(cached)
    if count is None or count <= 0:
        return None
    if ntype == 'VEHICLE':
        base = ratio(cached, 'vehicle_outside_drivable')
        if base is None:
            base = ratio(cached, 'outside_drivable')
        if base is None:
            return None
        lane = ratio(cached, 'vehicle_off_lane_aux', denominator_key='vehicle_lane_aux_valid')
        use_lane_aux = bool(cached.get('use_lane_aux_in_score', True))
        lane_weight = finite_float(cached.get('risk_lane_aux_weight')) or 0.05
        score = base + (lane_weight * lane if use_lane_aux and lane is not None else 0.0)
        return float(max(0.0, min(1.0, score)))
    if ntype == 'PEDESTRIAN':
        score = ratio(cached, 'ped_invalid_buffered')
        return score
    return None


def csv_value(value):
    if value is None:
        return ''
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def extract_split(env_path, split, output_path, max_history_length, prediction_horizon):
    env = load_env(env_path)
    rows = []
    missing_counts = {column: 0 for column in FEATURE_COLUMNS}
    for scene in env.scenes:
        timesteps = np.arange(0, max(0, scene.timesteps - prediction_horizon), dtype=int)
        for node_type in env.NodeType:
            present = scene.present_nodes(
                timesteps,
                type=node_type,
                min_history_timesteps=1,
                min_future_timesteps=prediction_horizon,
                return_robot=True,
            )
            for timestep, nodes in present.items():
                for node in nodes:
                    timestep_range = np.array([int(timestep) - max_history_length, int(timestep)])
                    cached = _node_cached_polygon_optional(node, timestep_range)
                    row = {
                        'scene_id': scene.name,
                        'node_id': node.id,
                        'node_type': str(node.type),
                        'timestep': int(timestep),
                        'original_semantic_score': semantic_score_from_window(cached, node.type),
                        'semantic_score': semantic_score_from_window(cached, node.type),
                        'semantic_score_polygon_cached': semantic_score_from_window(cached, node.type),
                        'vehicle_outside_drivable_ratio': ratio(cached, 'vehicle_outside_drivable'),
                        'vehicle_off_lane_aux_ratio': ratio(cached, 'vehicle_off_lane_aux',
                                                            denominator_key='vehicle_lane_aux_valid'),
                        'vehicle_lane_aux_valid': ratio(cached, 'vehicle_lane_aux_valid'),
                        'vehicle_inside_drivable': ratio(cached, 'vehicle_inside_drivable'),
                        'vehicle_on_lane': ratio(cached, 'vehicle_on_lane'),
                        'ped_invalid_buffered_ratio': ratio(cached, 'ped_invalid_buffered'),
                        'ped_on_vehicle_area': ratio(cached, 'ped_on_vehicle_area'),
                        'ped_on_ped_area_buffered': ratio(cached, 'ped_on_ped_area_buffered'),
                        'ped_on_ped_area': ratio(cached, 'ped_on_ped_area'),
                        'ped_on_walkway': ratio(cached, 'ped_on_walkway'),
                        'ped_unknown_area': ratio(cached, 'ped_unknown_area'),
                        'valid_count': valid_count(cached),
                        'fallback_reason': cached.get('fallback_reason') if isinstance(cached, dict) else 'missing_cached_history',
                        'semantic_rule_source': cached.get('semantic_rule_source') if isinstance(cached, dict) else '',
                    }
                    for key, value in row.items():
                        if value is None or value == '':
                            missing_counts[key] = missing_counts.get(key, 0) + 1
                    rows.append(row)

    Path(os.path.dirname(output_path)).mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FEATURE_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in FEATURE_COLUMNS})
    return {
        'split': split,
        'input_pkl': env_path,
        'output_csv': output_path,
        'rows': len(rows),
        'missing_counts': missing_counts,
    }


def write_json(path, payload):
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='experiments/processed')
    parser.add_argument('--output_dir', default=OUTPUT_DIR)
    parser.add_argument('--max_history_length', type=int, default=1)
    parser.add_argument('--prediction_horizon', type=int, default=6)
    args = parser.parse_args()

    output_dir = resolve(args.output_dir)
    data_dir = resolve(args.data_dir)
    summaries = {}
    test_status = {
        'test_semantic_cache_available': False,
        'test_feature_extraction': 'skipped',
        'calibrated_semantic_scores_test': 'not_generated',
        'reason': None,
    }
    for split, filename in DEFAULT_SPLITS.items():
        env_path = os.path.join(data_dir, filename)
        output_path = os.path.join(output_dir, f'semantic_rule_features_{split}.csv')
        if split == 'test' and not os.path.exists(env_path):
            test_status['reason'] = f'missing semantic cached pkl: {env_path}'
            continue
        if not os.path.exists(env_path):
            raise FileNotFoundError(f'{split} semantic cached pkl not found: {env_path}')
        summaries[split] = extract_split(
            env_path,
            split,
            output_path,
            args.max_history_length,
            args.prediction_horizon,
        )
        if split == 'test':
            test_status.update({
                'test_semantic_cache_available': True,
                'test_feature_extraction': 'completed',
                'calibrated_semantic_scores_test': 'pending_apply',
                'reason': None,
            })

    write_json(os.path.join(output_dir, 'semantic_rule_feature_extraction_summary.json'), summaries)
    write_json(os.path.join(output_dir, 'test_status.json'), test_status)
    print(json.dumps({'summaries': summaries, 'test_status': test_status}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
