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
from torch.utils import data as torch_data


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
TRAJECTRON_ROOT = os.path.join(PROJECT_ROOT, 'trajectron')
if TRAJECTRON_ROOT not in sys.path:
    sys.path.insert(0, TRAJECTRON_ROOT)

from model.components.risk.anomaly_quantification import AnomalyQuantificationModule  # noqa: E402
from model.dataset import EnvironmentDataset, collate, restore  # noqa: E402
from model.trajectron import unpack_batch  # noqa: E402


CSV_FIELDS = [
    'experiment_name',
    'split',
    'batch_index',
    'node_type',
    'scene_id',
    'node_id',
    'timestep',
    'x',
    'y',
    'semantic_score',
    'semantic_rule_active',
    'semantic_fallback_reason',
    'inside_drivable_area',
    'outside_drivable_area',
    'dynamic_score',
    'proximity_score',
    'risk_score',
]


def resolve_repo_path(path):
    if os.path.isabs(path):
        return path
    cwd_path = os.path.abspath(path)
    if os.path.exists(cwd_path):
        return cwd_path
    return os.path.join(PROJECT_ROOT, path)


def load_json(path):
    with open(resolve_repo_path(path), 'r', encoding='utf-8') as f:
        payload = json.load(f)
    base_config = payload.pop('base_config', None)
    if base_config:
        base = load_json(base_config)
        base.update(payload)
        payload = base
    return payload


def load_environment(path):
    with open(path, 'rb') as f:
        try:
            return dill.load(f)
        except (TypeError, UnicodeDecodeError):
            f.seek(0)
            return dill.load(f, encoding='latin1')


def tensor_value(value, index):
    if not isinstance(value, torch.Tensor):
        return None
    flat = value.detach().cpu().reshape(-1)
    if index >= flat.numel():
        return None
    item = flat[index]
    return float(item.item()) if torch.isfinite(item) else None


def list_value(context, key, index, default=None):
    if not isinstance(context, dict):
        return default
    value = context.get(key, default)
    if isinstance(value, (list, tuple)):
        return value[index] if index < len(value) else default
    return value


def drivable_status(context, index, x, y, hyperparams):
    scene_map = list_value(context, 'scene_map', index, None)
    formula = hyperparams.get('semantic_xy_to_pixel_formula', None)
    channel = hyperparams.get('semantic_vehicle_drivable_channel', None)
    if scene_map is None or formula is None or channel is None:
        return None, None
    data = np.asarray(scene_map.data)
    if data.ndim != 3:
        return None, None
    channel = int(channel)
    h = np.asarray(scene_map.homography, dtype=float)
    if formula in ('inv_homography', 'inverse', 'inv'):
        h = np.linalg.inv(h)
    point = np.asarray([[x, y, 1.0]], dtype=float).T
    mapped = (h @ point).reshape(-1)
    px = int(round(mapped[0]))
    py = int(round(mapped[1]))
    in_bounds = 0 <= px < data.shape[1] and 0 <= py < data.shape[2]
    if not in_bounds:
        return False, True
    inside = bool(data[channel, px, py] > 0)
    return inside, not inside


def summarize(values):
    arr = np.asarray([value for value in values if value is not None and np.isfinite(value)], dtype=float)
    if arr.size == 0:
        return None, None, None
    return float(np.mean(arr)), float(np.max(arr)), float(np.std(arr))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_name', default='baseline_int_ee_me')
    parser.add_argument('--config', default='configs/train_int_ee_me.json')
    parser.add_argument('--data_dir', default=None)
    parser.add_argument('--eval_data_dict', default=None)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_batches', type=int, default=None)
    parser.add_argument('--semantic_debug_json', default='results/semantic_map_input_debug.json')
    args = parser.parse_args()

    hyperparams = load_json(args.config)
    debug_json = resolve_repo_path(args.semantic_debug_json)
    if os.path.exists(debug_json):
        with open(debug_json, 'r', encoding='utf-8') as f:
            semantic_debug = json.load(f)
        if semantic_debug.get('semantic_gate_ready', False):
            hyperparams['semantic_xy_to_pixel_formula'] = semantic_debug.get('selected_xy_to_pixel_formula')
            hyperparams['semantic_vehicle_drivable_channel'] = semantic_debug.get('candidate_drivable_channel')

    hyperparams['use_risk_module'] = True
    hyperparams['risk_semantic_weight'] = 0.1
    hyperparams.setdefault('risk_dynamic_weight', 0.4)
    hyperparams.setdefault('risk_proximity_weight', 0.2)
    hyperparams.setdefault('dynamic_edges', 'yes')
    hyperparams.setdefault('edge_addition_filter', [0.25, 0.5, 0.75, 1.0])
    hyperparams.setdefault('edge_removal_filter', [1.0, 0.0])
    hyperparams.setdefault('incl_robot_node', False)

    data_dir = resolve_repo_path(args.data_dir or hyperparams.get('data_dir', 'experiments/processed'))
    eval_data_dict = args.eval_data_dict or hyperparams.get('eval_data_dict', 'nuScenes_val_mini_full.pkl')
    env = load_environment(os.path.join(data_dir, eval_data_dict))
    dataset = EnvironmentDataset(env,
                                 hyperparams['state'],
                                 hyperparams['pred_state'],
                                 node_freq_mult=False,
                                 scene_freq_mult=False,
                                 hyperparams=hyperparams,
                                 min_history_timesteps=hyperparams['minimum_history_length'],
                                 min_future_timesteps=hyperparams['prediction_horizon'],
                                 return_robot=not hyperparams.get('incl_robot_node', False))

    rows = []
    fallback_reasons = Counter()
    values = {'semantic': [], 'dynamic': [], 'proximity': [], 'risk': []}
    active_batches = 0
    checked = 0
    outside = 0
    num_agents = 0
    vehicle_agents = 0
    pedestrian_agents = 0

    batch_index = 0
    for node_type_dataset in dataset:
        loader = torch_data.DataLoader(node_type_dataset,
                                       collate_fn=collate,
                                       pin_memory=False,
                                       batch_size=args.batch_size,
                                       shuffle=False,
                                       num_workers=0)
        aqm = AnomalyQuantificationModule(hyperparams, node_type_dataset.node_type)
        for batch in loader:
            if args.max_batches is not None and batch_index >= args.max_batches:
                break
            (first_history_index,
             x_t,
             _,
             _,
             _,
             _,
             _,
             _,
             _,
             semantic_context) = unpack_batch(batch)
            semantic_context = restore(semantic_context)
            risk = aqm(x_t, agent_type=node_type_dataset.node_type, semantic_context=semantic_context)
            debug = aqm.last_debug
            if debug.get('semantic_rule_active'):
                active_batches += 1
            fallback_reasons[str(debug.get('semantic_fallback_reason'))] += 1
            checked += int(debug.get('vehicle_drivable_checked_count') or 0)
            outside += int(debug.get('vehicle_outside_drivable_count') or 0)
            for key, debug_key in [
                ('semantic', 'semantic_score'),
                ('dynamic', 'dynamic_score'),
                ('proximity', 'proximity_score'),
                ('risk', 'risk_score'),
            ]:
                tensor = debug.get(debug_key)
                if isinstance(tensor, torch.Tensor):
                    values[key].extend([float(v) for v in tensor.detach().cpu().reshape(-1).tolist()])
            for idx in range(x_t.shape[0]):
                x = tensor_value(x_t[:, -1, 0], idx)
                y = tensor_value(x_t[:, -1, 1], idx)
                inside, outside_drivable = drivable_status(semantic_context, idx, x, y, hyperparams) if x is not None and y is not None else (None, None)
                node_type_name = str(node_type_dataset.node_type)
                num_agents += 1
                vehicle_agents += int(node_type_name == 'VEHICLE')
                pedestrian_agents += int(node_type_name == 'PEDESTRIAN')
                rows.append({
                    'experiment_name': args.experiment_name,
                    'split': 'eval',
                    'batch_index': batch_index,
                    'node_type': node_type_name,
                    'scene_id': list_value(semantic_context, 'scene_id', idx, None),
                    'node_id': list_value(semantic_context, 'node_id', idx, None),
                    'timestep': list_value(semantic_context, 'timestep', idx, None),
                    'x': x,
                    'y': y,
                    'semantic_score': tensor_value(debug.get('semantic_score'), idx),
                    'semantic_rule_active': debug.get('semantic_rule_active'),
                    'semantic_fallback_reason': debug.get('semantic_fallback_reason'),
                    'inside_drivable_area': inside,
                    'outside_drivable_area': outside_drivable,
                    'dynamic_score': tensor_value(debug.get('dynamic_score'), idx),
                    'proximity_score': tensor_value(debug.get('proximity_score'), idx),
                    'risk_score': tensor_value(risk, idx),
                })
            batch_index += 1
        if args.max_batches is not None and batch_index >= args.max_batches:
            break

    semantic_mean, semantic_max, semantic_std = summarize(values['semantic'])
    dynamic_mean, dynamic_max, dynamic_std = summarize(values['dynamic'])
    proximity_mean, proximity_max, proximity_std = summarize(values['proximity'])
    risk_mean, risk_max, risk_std = summarize(values['risk'])
    semantic_arr = np.asarray(values['semantic'], dtype=float)
    finite_semantic = semantic_arr[np.isfinite(semantic_arr)] if semantic_arr.size else np.asarray([])
    semantic_nonzero = float(np.mean(finite_semantic > 0)) if finite_semantic.size else 0.0
    if finite_semantic.size == 0:
        all_zero_reason = 'no_semantic_scores'
    elif np.all(finite_semantic == 0):
        all_zero_reason = 'all_checked_vehicle_points_inside_drivable_area' if checked > 0 and active_batches > 0 else 'rule_inactive_or_fallback'
        if checked == 0:
            all_zero_reason = 'no_vehicle_points_checked'
    else:
        all_zero_reason = None

    payload = {
        'experiment_name': args.experiment_name,
        'semantic_score_mean': semantic_mean,
        'semantic_score_max': semantic_max,
        'semantic_score_std': semantic_std,
        'semantic_score_nonzero_ratio': semantic_nonzero,
        'semantic_score_all_zero_reason': all_zero_reason,
        'semantic_rule_active': active_batches > 0,
        'active_batch_count': active_batches,
        'vehicle_drivable_checked_count': checked,
        'vehicle_outside_drivable_count': outside,
        'vehicle_outside_drivable_ratio': float(outside / max(checked, 1)),
        'semantic_risk_fallback_ratio': 0.0 if active_batches > 0 else 1.0,
        'num_agents': num_agents,
        'num_vehicle_agents': vehicle_agents,
        'num_pedestrian_agents': pedestrian_agents,
        'fallback_reasons_count': dict(fallback_reasons),
        'dynamic_score_mean': dynamic_mean,
        'dynamic_score_max': dynamic_max,
        'dynamic_score_std': dynamic_std,
        'proximity_score_mean': proximity_mean,
        'proximity_score_max': proximity_max,
        'proximity_score_std': proximity_std,
        'risk_score_mean': risk_mean,
        'risk_score_max': risk_max,
        'risk_score_std': risk_std,
        'warning': 'semantic scores are mostly 1.0; coordinate mapping may be wrong'
        if semantic_mean is not None and semantic_mean > 0.8 else None,
    }

    results_dir = os.path.join(PROJECT_ROOT, 'results')
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    json_path = os.path.join(results_dir, 'semantic_rule_debug.json')
    csv_path = os.path.join(results_dir, 'semantic_risk_scores_eval.csv')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in CSV_FIELDS})
    print(f'Wrote semantic rule debug JSON: {json_path}')
    print(f'Wrote semantic risk score CSV: {csv_path}')
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
