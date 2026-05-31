import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import dill
import numpy as np
import torch


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
TRAJECTRON_ROOT = os.path.join(PROJECT_ROOT, 'trajectron')
if TRAJECTRON_ROOT not in sys.path:
    sys.path.insert(0, TRAJECTRON_ROOT)

from model.components.risk.anomaly_quantification import AnomalyQuantificationModule  # noqa: E402


CSV_FIELDS = [
    'experiment_name',
    'split',
    'data_dict_path',
    'semantic_metadata_debug_limit',
    'semantic_metadata_is_full_mini',
    'scene_id',
    'map_name',
    'node_type',
    'node_id',
    'timestep_start',
    'timestep_end',
    'global_x_last',
    'global_y_last',
    'local_x_last',
    'local_y_last',
    'inside_drivable_area_polygon',
    'outside_drivable_area_polygon',
    'semantic_score_polygon_v2',
    'semantic_score_raster_v1',
    'dynamic_score',
    'proximity_score',
    'risk_score',
    'fallback_reason',
]


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def load_json(path):
    with open(resolve(path), 'r', encoding='utf-8') as f:
        payload = json.load(f)
    base_config = payload.pop('base_config', None)
    if base_config:
        base = load_json(base_config)
        base.update(payload)
        payload = base
    return payload


def load_env(path):
    with open(path, 'rb') as f:
        try:
            return dill.load(f)
        except (TypeError, UnicodeDecodeError):
            f.seek(0)
            return dill.load(f, encoding='latin1')


def node_array(node, timestep_range, state):
    try:
        return node.get(timestep_range, state, padding=np.nan)
    except Exception:
        return None


def scalar(tensor):
    if isinstance(tensor, torch.Tensor) and tensor.numel():
        value = tensor.detach().cpu().reshape(-1)[0]
        return float(value.item()) if torch.isfinite(value) else None
    return None


def summarize(values):
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {'mean': None, 'max': None, 'std': None, 'nonzero_ratio': None}
    return {
        'mean': float(np.mean(arr)),
        'max': float(np.max(arr)),
        'std': float(np.std(arr)),
        'nonzero_ratio': float(np.mean(arr > 0)),
    }


def polygon_inside_last(debug):
    checked = int(debug.get('polygon_vehicle_checked_count') or 0)
    outside = int(debug.get('polygon_vehicle_outside_count') or 0)
    if checked <= 0:
        return None, None
    return outside < checked, outside > 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_name', default='baseline_int_ee_me')
    parser.add_argument('--config', default='configs/train_int_ee_me.json')
    parser.add_argument('--data_dir', default='experiments/processed')
    parser.add_argument('--eval_data_dict', default='nuScenes_val_mini_full_semantic.pkl')
    parser.add_argument('--dataroot', default='experiments/nuScenes')
    parser.add_argument('--output_dir', default='results/semantic_polygon_debug')
    parser.add_argument('--output_json', default=None)
    parser.add_argument('--output_csv', default=None)
    args = parser.parse_args()

    output_dir = resolve(args.output_dir)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    data_dict_path = resolve(os.path.join(args.data_dir, args.eval_data_dict))
    env = load_env(data_dict_path)
    semantic_debug_limit = getattr(env, 'semantic_metadata_debug_limit', None)
    semantic_is_full_mini = semantic_debug_limit is None
    hyperparams = load_json(args.config)
    hyperparams['semantic_nuscenes_dataroot'] = resolve(args.dataroot)
    hyperparams['risk_semantic_weight'] = 0.1
    hyperparams.setdefault('risk_dynamic_weight', 0.4)
    hyperparams.setdefault('risk_proximity_weight', 0.2)

    rows = []
    polygon_scores = []
    raster_scores = []
    dynamic_scores = []
    proximity_scores = []
    risk_scores = []
    fallback_reasons = Counter()
    polygon_checked = 0
    polygon_outside = 0
    vehicle_nodes = 0
    pedestrian_nodes = 0

    for scene in env.scenes:
        for node in scene.nodes:
            node_type_name = str(node.type)
            vehicle_nodes += int(node_type_name == 'VEHICLE')
            pedestrian_nodes += int(node_type_name == 'PEDESTRIAN')
            state = hyperparams['state'].get(node.type, hyperparams['state'].get(node_type_name))
            if state is None:
                continue
            timestep_range = np.array([node.first_timestep, node.last_timestep])
            history = node_array(node, timestep_range, state)
            if history is None:
                continue
            global_history = node_array(node, timestep_range, {'global_position': ['x', 'y']})
            local_history = node_array(node, timestep_range, {'position': ['x', 'y']})
            context = {
                'scene_id': [scene.name],
                'node_id': [node.id],
                'node_type': [node_type_name],
                'map_name': [getattr(scene, 'map_name', getattr(node, 'map_name', None))],
                'global_history': [global_history],
                'local_history': [local_history],
                'scene_map': [scene.map.get(node.type) if scene.map is not None and node.type in scene.map else None],
            }

            history_t = torch.tensor(history, dtype=torch.float).unsqueeze(0)
            polygon_hyp = dict(hyperparams)
            polygon_hyp['semantic_rule_source'] = 'polygon_drivable_area_v2'
            polygon_aqm = AnomalyQuantificationModule(polygon_hyp, node.type)
            polygon_risk = polygon_aqm(history_t, agent_type=node.type, semantic_context=context)
            polygon_debug = polygon_aqm.last_debug

            raster_hyp = dict(hyperparams)
            raster_hyp['semantic_rule_source'] = 'raster_v1'
            raster_hyp.setdefault('semantic_vehicle_drivable_channel', 0)
            raster_hyp.setdefault('semantic_xy_to_pixel_formula', 'homography')
            raster_aqm = AnomalyQuantificationModule(raster_hyp, node.type)
            raster_risk = raster_aqm(history_t, agent_type=node.type, semantic_context=context)
            raster_debug = raster_aqm.last_debug

            polygon_score = scalar(polygon_debug.get('semantic_score'))
            raster_score = scalar(raster_debug.get('semantic_score'))
            dynamic_score = scalar(polygon_debug.get('dynamic_score'))
            proximity_score = scalar(polygon_debug.get('proximity_score'))
            risk_score = scalar(polygon_risk)
            polygon_scores.append(polygon_score)
            raster_scores.append(raster_score)
            dynamic_scores.append(dynamic_score)
            proximity_scores.append(proximity_score)
            risk_scores.append(risk_score)
            fallback_reasons[str(polygon_debug.get('polygon_semantic_fallback_reason') or polygon_debug.get('semantic_fallback_reason'))] += 1
            polygon_checked += int(polygon_debug.get('polygon_vehicle_checked_count') or 0)
            polygon_outside += int(polygon_debug.get('polygon_vehicle_outside_count') or 0)
            inside_last, outside_last = polygon_inside_last(polygon_debug)
            last_global = global_history[-1] if isinstance(global_history, np.ndarray) and global_history.size else [None, None]
            last_local = local_history[-1] if isinstance(local_history, np.ndarray) and local_history.size else [None, None]
            rows.append({
                'experiment_name': args.experiment_name,
                'split': 'eval',
                'data_dict_path': data_dict_path,
                'semantic_metadata_debug_limit': semantic_debug_limit,
                'semantic_metadata_is_full_mini': semantic_is_full_mini,
                'scene_id': scene.name,
                'map_name': getattr(scene, 'map_name', getattr(node, 'map_name', None)),
                'node_type': node_type_name,
                'node_id': node.id,
                'timestep_start': int(node.first_timestep),
                'timestep_end': int(node.last_timestep),
                'global_x_last': last_global[0],
                'global_y_last': last_global[1],
                'local_x_last': last_local[0],
                'local_y_last': last_local[1],
                'inside_drivable_area_polygon': inside_last,
                'outside_drivable_area_polygon': outside_last,
                'semantic_score_polygon_v2': polygon_score,
                'semantic_score_raster_v1': raster_score,
                'dynamic_score': dynamic_score,
                'proximity_score': proximity_score,
                'risk_score': risk_score,
                'fallback_reason': polygon_debug.get('polygon_semantic_fallback_reason') or polygon_debug.get('semantic_fallback_reason'),
            })

    polygon_summary = summarize(polygon_scores)
    payload = {
        'experiment_name': args.experiment_name,
        'data_path': data_dict_path,
        'data_dict_path': data_dict_path,
        'semantic_metadata_debug_limit': semantic_debug_limit,
        'semantic_metadata_is_full_mini': semantic_is_full_mini,
        'semantic_metadata_version': getattr(env, 'semantic_metadata_version', None),
        'num_scenes_checked': len(env.scenes),
        'semantic_rule_source': 'polygon_drivable_area_v2',
        'raster_reference_source': 'raster_v1_union_lane_road_segment_drivable_area',
        'num_agents': len(rows),
        'num_vehicle_agents': vehicle_nodes,
        'num_pedestrian_agents': pedestrian_nodes,
        'polygon_vehicle_checked_count': int(polygon_checked),
        'polygon_vehicle_outside_count': int(polygon_outside),
        'polygon_vehicle_outside_ratio': float(polygon_outside / max(polygon_checked, 1)),
        'polygon_semantic_score_mean': polygon_summary['mean'],
        'polygon_semantic_score_max': polygon_summary['max'],
        'polygon_semantic_score_std': polygon_summary['std'],
        'polygon_semantic_score_nonzero_ratio': polygon_summary['nonzero_ratio'],
        'polygon_semantic_fallback_ratio': float(sum(v for k, v in fallback_reasons.items() if k != 'None') / max(len(rows), 1)),
        'fallback_reasons_count': dict(fallback_reasons),
        'semantic_score_raster_v1': summarize(raster_scores),
        'dynamic_score': summarize(dynamic_scores),
        'proximity_score': summarize(proximity_scores),
        'risk_score': summarize(risk_scores),
    }
    if polygon_summary['max'] is not None and polygon_summary['mean'] is not None and polygon_summary['mean'] > 0.8:
        payload['warning'] = 'polygon semantic score is very high; check coordinate frame before training.'
    elif polygon_summary['max'] == 0:
        payload['semantic_score_all_zero_reason'] = (
            'all_checked_vehicle_points_inside_drivable_area'
            if polygon_checked > 0 else 'rule_inactive_or_fallback'
        )

    json_path = resolve(args.output_json) if args.output_json else os.path.join(output_dir, 'polygon_semantic_rule_debug.json')
    csv_path = resolve(args.output_csv) if args.output_csv else os.path.join(output_dir, 'polygon_semantic_risk_scores_eval.csv')
    Path(os.path.dirname(json_path)).mkdir(parents=True, exist_ok=True)
    Path(os.path.dirname(csv_path)).mkdir(parents=True, exist_ok=True)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
