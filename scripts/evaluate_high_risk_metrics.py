import argparse
import csv
import json
import os
import sys
from pathlib import Path

import dill
import numpy as np
import torch


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
TRAJECTRON_ROOT = os.path.join(PROJECT_ROOT, 'trajectron')
if TRAJECTRON_ROOT not in sys.path:
    sys.path.insert(0, TRAJECTRON_ROOT)

from evaluation.evaluation import compute_ade, compute_fde  # noqa: E402
from model.dataset import get_timesteps_data  # noqa: E402
from model.model_registrar import ModelRegistrar  # noqa: E402
from model.trajectron import Trajectron, unpack_batch  # noqa: E402
from utils import prediction_output_to_trajectories  # noqa: E402


DEFAULT_THRESHOLDS = [0.1, 0.2, 0.3, 0.5]
RISK_SCORE_FIELDS = [
    'experiment_name',
    'source',
    'aqm_weight_source',
    'risk_semantic_weight',
    'risk_dynamic_weight',
    'risk_proximity_weight',
    'epoch',
    'split',
    'batch_index',
    'scene_id',
    'node_id',
    'timestep',
    'node_type',
    'risk_score',
    'semantic_score',
    'dynamic_score',
    'proximity_score',
    'semantic_risk_normalized',
    'dynamic_risk_normalized',
    'proximity_risk_normalized',
    'weighted_semantic_contribution',
    'weighted_dynamic_contribution',
    'weighted_proximity_contribution',
    'semantic_risk_fallback_ratio',
]


def resolve_repo_path(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    cwd_path = os.path.abspath(path)
    if os.path.exists(cwd_path):
        return cwd_path
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))


def load_hyperparams(config_path):
    config_path = resolve_repo_path(config_path)
    with open(config_path, 'r', encoding='utf-8') as f:
        hyperparams = json.load(f)
    base_config = hyperparams.pop('base_config', None)
    if base_config is not None:
        base_path = resolve_repo_path(base_config)
        if not os.path.exists(base_path):
            base_path = os.path.abspath(os.path.join(os.path.dirname(config_path), base_config))
        base_hyperparams = load_hyperparams(base_path)
        base_hyperparams.update(hyperparams)
        hyperparams = base_hyperparams
        hyperparams['base_config'] = base_path
    return hyperparams


def apply_runtime_defaults(hyperparams):
    hyperparams.setdefault('dynamic_edges', 'yes')
    hyperparams.setdefault('edge_state_combine_method', 'sum')
    hyperparams.setdefault('edge_influence_combine_method', 'attention')
    hyperparams.setdefault('edge_addition_filter', [0.25, 0.5, 0.75, 1.0])
    hyperparams.setdefault('edge_removal_filter', [1.0, 0.0])
    hyperparams.setdefault('offline_scene_graph', 'yes')
    hyperparams.setdefault('incl_robot_node', False)
    hyperparams.setdefault('node_freq_mult_train', False)
    hyperparams.setdefault('node_freq_mult_eval', False)
    hyperparams.setdefault('scene_freq_mult_train', False)
    hyperparams.setdefault('scene_freq_mult_eval', False)
    hyperparams.setdefault('scene_freq_mult_viz', False)
    hyperparams.setdefault('edge_encoding', True)
    hyperparams.setdefault('use_map_encoding', False)
    hyperparams.setdefault('augment', False)
    hyperparams.setdefault('override_attention_radius', [])
    hyperparams.setdefault('eval_batch_size', hyperparams.get('batch_size', 32))
    return hyperparams


def apply_risk_weight_overrides(hyperparams, args):
    overrides = {
        'risk_semantic_weight': args.risk_semantic_weight,
        'risk_dynamic_weight': args.risk_dynamic_weight,
        'risk_proximity_weight': args.risk_proximity_weight,
    }
    active = any(value is not None for value in overrides.values())
    if active:
        for key, value in overrides.items():
            if value is not None:
                hyperparams[key] = float(value)
        return 'cli_override_calibrated'
    return 'config'


def load_environment(path):
    with open(path, 'rb') as f:
        try:
            return dill.load(f)
        except (TypeError, UnicodeDecodeError):
            f.seek(0)
            return dill.load(f, encoding='latin1')


def tensor_item(value, index):
    if not isinstance(value, torch.Tensor):
        return None
    flat = value.detach().cpu().reshape(-1)
    if flat.numel() <= index:
        return None
    item = flat[index]
    return float(item.item()) if torch.isfinite(item) else None


def node_key(scene_name, timestep, node):
    return (str(scene_name), int(timestep), str(node.type), str(node.id))


def predict_scene_with_risk(trajectron,
                            scene,
                            timesteps,
                            ph,
                            num_samples,
                            risk_rows,
                            risk_lookup,
                            experiment_name,
                            aqm_metadata,
                            batch_index_start=0):
    predictions_dict = {}
    batch_index = batch_index_start

    for node_type in trajectron.env.NodeType:
        if node_type not in trajectron.pred_state:
            continue

        model = trajectron.node_models_dict[node_type]
        batch = get_timesteps_data(env=trajectron.env,
                                   scene=scene,
                                   t=timesteps,
                                   node_type=node_type,
                                   state=trajectron.state,
                                   pred_state=trajectron.pred_state,
                                   edge_types=model.edge_types,
                                   min_ht=trajectron.min_ht,
                                   max_ht=trajectron.max_ht,
                                   min_ft=ph,
                                   max_ft=ph,
                                   hyperparams=trajectron.hyperparams)
        if batch is None:
            continue
        batch_data, nodes, timesteps_o = batch

        (first_history_index,
         x_t,
         _,
         x_st_t,
         _,
         neighbors_data_st,
         neighbors_edge_value,
         robot_traj_st_t,
         map_data,
         semantic_context) = unpack_batch(batch_data)

        x = x_t.to(trajectron.device)
        x_st_t = x_st_t.to(trajectron.device)
        if robot_traj_st_t is not None:
            robot_traj_st_t = robot_traj_st_t.to(trajectron.device)
        if type(map_data) == torch.Tensor:
            map_data = map_data.to(trajectron.device)

        predictions = model.predict(inputs=x,
                                    inputs_st=x_st_t,
                                    first_history_indices=first_history_index,
                                    neighbors=neighbors_data_st,
                                    neighbors_edge_value=neighbors_edge_value,
                                    robot=robot_traj_st_t,
                                    map=map_data,
                                    semantic_context=semantic_context,
                                    prediction_horizon=ph,
                                    num_samples=num_samples,
                                    z_mode=False,
                                    gmm_mode=False,
                                    full_dist=False,
                                    all_z_sep=False)
        predictions_np = predictions.cpu().detach().numpy()

        risk_scores = getattr(model, 'risk_scores', None)
        aqm_debug = getattr(model, 'last_aqm_debug', None) or {}
        semantic_fallback = aqm_debug.get('semantic_risk_fallback_ratio', None)

        for i, ts in enumerate(timesteps_o):
            if ts not in predictions_dict:
                predictions_dict[ts] = {}
            predictions_dict[ts][nodes[i]] = np.transpose(predictions_np[:, [i]], (1, 0, 2, 3))

            risk_value = tensor_item(risk_scores, i)
            key = node_key(scene.name, ts, nodes[i])
            if risk_value is not None:
                risk_lookup[key] = risk_value
            risk_rows.append({
                'experiment_name': experiment_name,
                'source': 'eval',
                **aqm_metadata,
                'epoch': 'hr_eval',
                'split': 'eval',
                'batch_index': batch_index,
                'scene_id': scene.name,
                'node_id': nodes[i].id,
                'timestep': int(ts),
                'node_type': str(nodes[i].type),
                'risk_score': risk_value,
                'semantic_score': tensor_item(aqm_debug.get('semantic_score', None), i),
                'dynamic_score': tensor_item(aqm_debug.get('dynamic_score', None), i),
                'proximity_score': tensor_item(aqm_debug.get('proximity_score', None), i),
                'semantic_risk_normalized': tensor_item(aqm_debug.get('semantic_risk_normalized', None), i),
                'dynamic_risk_normalized': tensor_item(aqm_debug.get('dynamic_risk_normalized', None), i),
                'proximity_risk_normalized': tensor_item(aqm_debug.get('proximity_risk_normalized', None), i),
                'weighted_semantic_contribution': tensor_item(aqm_debug.get('weighted_semantic_contribution', None), i),
                'weighted_dynamic_contribution': tensor_item(aqm_debug.get('weighted_dynamic_contribution', None), i),
                'weighted_proximity_contribution': tensor_item(aqm_debug.get('weighted_proximity_contribution', None), i),
                'semantic_risk_fallback_ratio': semantic_fallback,
            })
        batch_index += 1

    return predictions_dict, batch_index


def append_metric(metrics, risk_value, ade_errors, fde_errors):
    finite_ade = np.asarray(ade_errors, dtype=float)
    finite_fde = np.asarray(fde_errors, dtype=float)
    finite_ade = finite_ade[np.isfinite(finite_ade)]
    finite_fde = finite_fde[np.isfinite(finite_fde)]
    if finite_ade.size == 0 or finite_fde.size == 0:
        return
    metrics['risk_scores'].append(float(risk_value))
    metrics['ade'].append(float(np.mean(finite_ade)))
    metrics['fde'].append(float(np.mean(finite_fde)))
    metrics['minade'].append(float(np.min(finite_ade)))
    metrics['minfde'].append(float(np.min(finite_fde)))


def summarize_hr(metrics, thresholds):
    rows = []
    all_risk = np.asarray(metrics['risk_scores'], dtype=float)
    total_count = int(all_risk.size)
    for threshold in thresholds:
        if total_count == 0:
            high_mask = np.asarray([], dtype=bool)
        else:
            high_mask = all_risk > threshold
        high_count = int(np.sum(high_mask))
        row = {
            'threshold': threshold,
            'high_risk_count': high_count,
            'high_risk_ratio': float(high_count / total_count) if total_count else None,
            'HR_ADE': None,
            'HR_FDE': None,
            'HR_minADE': None,
            'HR_minFDE': None,
            'reason': None,
        }
        if high_count > 0:
            row['HR_ADE'] = float(np.mean(np.asarray(metrics['ade'])[high_mask]))
            row['HR_FDE'] = float(np.mean(np.asarray(metrics['fde'])[high_mask]))
            row['HR_minADE'] = float(np.mean(np.asarray(metrics['minade'])[high_mask]))
            row['HR_minFDE'] = float(np.mean(np.asarray(metrics['minfde'])[high_mask]))
        elif total_count > 0:
            row['reason'] = 'no agents above high-risk threshold'
        else:
            row['reason'] = 'missing per-agent prediction/ground_truth/risk_score alignment'
        rows.append(row)
    return rows


def summarize_general(metrics):
    summary = {
        'ADE': None,
        'FDE': None,
        'minADE': None,
        'minFDE': None,
    }
    for key, out_key in [('ade', 'ADE'), ('fde', 'FDE'), ('minade', 'minADE'), ('minfde', 'minFDE')]:
        values = np.asarray(metrics.get(key, []), dtype=float)
        values = values[np.isfinite(values)]
        if values.size > 0:
            summary[out_key] = float(np.mean(values))
    return summary


def write_csv(path, fields, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_name', default='full_dranet')
    parser.add_argument('--config', default=None)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--results_dir', default='results')
    parser.add_argument('--thresholds', nargs='*', type=float, default=DEFAULT_THRESHOLDS)
    parser.add_argument('--num_samples', type=int, default=20)
    parser.add_argument('--eval_batch_size', type=int, default=None)
    parser.add_argument('--max_scenes', type=int, default=None)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--risk_semantic_weight', type=float, default=None)
    parser.add_argument('--risk_dynamic_weight', type=float, default=None)
    parser.add_argument('--risk_proximity_weight', type=float, default=None)
    args = parser.parse_args()

    config = args.config or os.path.join('configs', f'train_{args.experiment_name}.json')
    hyperparams = apply_runtime_defaults(load_hyperparams(config))
    aqm_weight_source = apply_risk_weight_overrides(hyperparams, args)
    experiment_name = hyperparams.get('experiment_name', args.experiment_name)
    risk_mask_source = 'model_aqm' if hyperparams.get('use_risk_module', False) else 'AQM_eval_only'
    if aqm_weight_source == 'cli_override_calibrated':
        risk_mask_source = f'{risk_mask_source}_calibrated'
    if risk_mask_source == 'AQM_eval_only':
        hyperparams['use_risk_module'] = True
        hyperparams['use_risk_attention'] = False
        hyperparams['use_risk_embedding'] = False
        hyperparams['use_risk_weighted_loss'] = False
    elif risk_mask_source == 'AQM_eval_only_calibrated':
        hyperparams['use_risk_module'] = True
        hyperparams['use_risk_attention'] = False
        hyperparams['use_risk_embedding'] = False
        hyperparams['use_risk_weighted_loss'] = False
    data_dir = resolve_repo_path(hyperparams.get('data_dir', 'experiments/processed'))
    eval_data_dict = hyperparams.get('eval_data_dict', 'nuScenes_val_mini_full.pkl')
    eval_path = os.path.join(data_dir, eval_data_dict)
    checkpoint = resolve_repo_path(args.checkpoint or os.path.join('checkpoints', f'{experiment_name}_best.pt'))
    results_dir = resolve_repo_path(os.path.join(args.results_dir, experiment_name))
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    if not os.path.exists(eval_path):
        raise FileNotFoundError(f'eval data not found: {eval_path}')
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f'checkpoint not found: {checkpoint}')

    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    env = load_environment(eval_path)
    if env.robot_type is None and hyperparams.get('incl_robot_node', False):
        env.robot_type = env.NodeType[0]
        for scene in env.scenes:
            scene.add_robot_from_nodes(env.robot_type)

    if hyperparams.get('offline_scene_graph', 'yes') == 'yes':
        for scene in env.scenes:
            if scene.temporal_scene_graph is None:
                scene.calculate_scene_graph(env.attention_radius,
                                            hyperparams['edge_addition_filter'],
                                            hyperparams['edge_removal_filter'])

    registrar = ModelRegistrar(results_dir, device)
    trajectron = Trajectron(registrar, hyperparams, None, device)
    trajectron.set_environment(env)
    trajectron.set_annealing_params()
    registrar.load_models_from_path(checkpoint, strict=False)
    registrar.to(device)
    trajectron.set_risk_warmup_ratio(1.0)

    ph = hyperparams['prediction_horizon']
    max_hl = hyperparams['maximum_history_length']
    eval_batch_size = args.eval_batch_size or int(hyperparams.get('eval_batch_size', 32))

    metrics = {'risk_scores': [], 'ade': [], 'fde': [], 'minade': [], 'minfde': []}
    risk_lookup = {}
    risk_rows = []
    aqm_metadata = {
        'aqm_weight_source': aqm_weight_source,
        'risk_semantic_weight': float(hyperparams.get('risk_semantic_weight', 0.0)),
        'risk_dynamic_weight': float(hyperparams.get('risk_dynamic_weight', 1.0)),
        'risk_proximity_weight': float(hyperparams.get('risk_proximity_weight', 1.0)),
    }
    batch_index = 0
    processed_agents = 0
    scenes = env.scenes[:args.max_scenes] if args.max_scenes is not None else env.scenes

    with torch.no_grad():
        for scene in scenes:
            timesteps = scene.sample_timesteps(eval_batch_size, min_future_timesteps=ph)
            predictions = {}
            scene_predictions, batch_index = predict_scene_with_risk(trajectron,
                                                                     scene,
                                                                     timesteps,
                                                                     ph,
                                                                     args.num_samples,
                                                                     risk_rows,
                                                                     risk_lookup,
                                                                     experiment_name,
                                                                     aqm_metadata,
                                                                     batch_index)
            predictions.update(scene_predictions)
            prediction_dict, _, futures_dict = prediction_output_to_trajectories(predictions,
                                                                                scene.dt,
                                                                                max_hl,
                                                                                ph,
                                                                                prune_ph_to_future=True)
            for timestep in prediction_dict:
                for node in prediction_dict[timestep]:
                    key = node_key(scene.name, timestep, node)
                    risk_value = risk_lookup.get(key)
                    if risk_value is None:
                        continue
                    ade_errors = compute_ade(prediction_dict[timestep][node],
                                             futures_dict[timestep][node])
                    fde_errors = compute_fde(prediction_dict[timestep][node],
                                             futures_dict[timestep][node])
                    append_metric(metrics, risk_value, ade_errors, fde_errors)
                    processed_agents += 1

    semantic_fallback_values = [
        float(row['semantic_risk_fallback_ratio'])
        for row in risk_rows
        if row.get('semantic_risk_fallback_ratio') is not None
    ]
    semantic_fallback = float(np.mean(semantic_fallback_values)) if semantic_fallback_values else None
    threshold_rows = summarize_hr(metrics, args.thresholds)
    general_metrics = summarize_general(metrics)
    computed_any = processed_agents > 0
    status = 'computed' if computed_any else 'coverage_only'
    reason = None if computed_any else 'missing per-agent prediction/ground_truth/risk_score alignment'
    if all(row['HR_ADE'] is None for row in threshold_rows):
        reason = reason or 'no agents above high-risk thresholds'

    payload = {
        'experiment_name': experiment_name,
        'checkpoint': checkpoint,
        'eval_data': eval_path,
        **general_metrics,
        'hr_metric_status': status,
        'risk_mask_source': risk_mask_source,
        **aqm_metadata,
        'reason': reason,
        'num_agents_with_prediction_gt_risk': processed_agents,
        'num_risk_rows': len(risk_rows),
        'thresholds': threshold_rows,
        'semantic_risk_fallback_ratio': semantic_fallback,
        'semantic_fallback_note': (
            'semantic map rule is fallback-only; current risk mainly reflects dynamic/proximity risk'
            if semantic_fallback is not None and semantic_fallback >= 1.0
            else None
        ),
    }

    hr_json = os.path.join(results_dir, 'hr_eval.json')
    hr_csv = os.path.join(results_dir, 'hr_eval.csv')
    risk_pt = os.path.join(results_dir, 'risk_scores_eval.pt')
    risk_csv = os.path.join(results_dir, 'risk_scores_eval.csv')

    with open(hr_json, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    write_csv(hr_csv,
              ['experiment_name', 'threshold', 'high_risk_count', 'high_risk_ratio',
               'HR_ADE', 'HR_FDE', 'HR_minADE', 'HR_minFDE',
               'hr_metric_status', 'risk_mask_source', 'aqm_weight_source',
               'risk_semantic_weight', 'risk_dynamic_weight', 'risk_proximity_weight',
               'reason', 'semantic_risk_fallback_ratio'],
              [dict(row,
                    experiment_name=experiment_name,
                    hr_metric_status=status,
                    risk_mask_source=risk_mask_source,
                    **aqm_metadata,
                    reason=row.get('reason') or reason,
                    semantic_risk_fallback_ratio=semantic_fallback)
               for row in threshold_rows])

    torch.save(risk_rows, risk_pt)
    write_csv(risk_csv, RISK_SCORE_FIELDS, risk_rows)

    print(f'Wrote HR eval JSON: {hr_json}')
    print(f'Wrote HR eval CSV: {hr_csv}')
    print(f'Wrote per-agent risk CSV: {risk_csv}')
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
