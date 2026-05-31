import argparse
import csv
import glob
import json
import math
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

from evaluate_high_risk_metrics import (  # noqa: E402
    apply_runtime_defaults,
    load_hyperparams,
    resolve_repo_path,
)


COMPONENT_FIELDS = [
    'component',
    'count',
    'mean',
    'std',
    'min',
    'p10',
    'p25',
    'p50',
    'p75',
    'p90',
    'p95',
    'max',
    'weight',
    'weighted_mean',
    'mean_share_of_risk_field',
    'source',
]

RULE_COVERAGE_FIELDS = [
    'rule',
    'applicable_count',
    'trigger_count',
    'trigger_ratio',
    'node_types',
]

RULE_ALIGNMENT_FIELDS = [
    'rule',
    'applicable_count',
    'trigger_count',
    'trigger_ratio',
    'mean_ADE_triggered',
    'mean_ADE_not_triggered',
    'delta_ADE',
    'mean_FDE_triggered',
    'mean_FDE_not_triggered',
    'delta_FDE',
    'pearson_ADE',
    'spearman_ADE',
    'pearson_FDE',
    'spearman_FDE',
]

RULE_KEYS = [
    'vehicle_outside_drivable',
    'vehicle_inside_drivable',
    'vehicle_on_lane',
    'vehicle_on_lane_connector',
    'vehicle_off_lane_aux',
    'vehicle_lane_aux_valid',
    'ped_invalid_buffered',
    'ped_invalid',
    'ped_on_walkway',
    'ped_on_crosswalk',
    'ped_on_ped_area',
    'ped_on_ped_area_buffered',
    'ped_near_ped_area_buffer',
    'ped_on_road_segment',
    'ped_on_lane',
    'ped_on_drivable_area',
    'ped_on_vehicle_area',
    'ped_unknown_area',
]


def read_csv_rows(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def finite_array(values):
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def maybe_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def stats_row(component, values, weight=None, risk_field_mean=None, source=None):
    arr = finite_array(values)
    row = {
        'component': component,
        'count': int(arr.size),
        'weight': weight,
        'source': source,
    }
    if arr.size == 0:
        for key in ['mean', 'std', 'min', 'p10', 'p25', 'p50', 'p75', 'p90', 'p95', 'max',
                    'weighted_mean', 'mean_share_of_risk_field']:
            row[key] = None
        return row
    row.update({
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'min': float(np.min(arr)),
        'p10': float(np.percentile(arr, 10)),
        'p25': float(np.percentile(arr, 25)),
        'p50': float(np.percentile(arr, 50)),
        'p75': float(np.percentile(arr, 75)),
        'p90': float(np.percentile(arr, 90)),
        'p95': float(np.percentile(arr, 95)),
        'max': float(np.max(arr)),
    })
    if weight is not None:
        # Rows named weighted_* already contain x * weight values, so their
        # mean is the actual contribution to the fused risk field.
        row['weighted_mean'] = (
            float(row['mean']) if component.startswith('weighted_') else float(weight * row['mean'])
        )
        row['mean_share_of_risk_field'] = (
            float(row['weighted_mean'] / risk_field_mean)
            if risk_field_mean not in (None, 0) and math.isfinite(float(risk_field_mean))
            else None
        )
    else:
        row['weighted_mean'] = None
        row['mean_share_of_risk_field'] = None
    return row


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_environment(path):
    with open(path, 'rb') as f:
        try:
            return dill.load(f)
        except (TypeError, UnicodeDecodeError):
            f.seek(0)
            return dill.load(f, encoding='latin1')


def load_edge_risk_values(attention_debug_dir, epoch):
    values = []
    for path in glob.glob(os.path.join(attention_debug_dir, f'epoch_{epoch}_*.pt')):
        payload = torch.load(path, map_location='cpu', weights_only=False)
        for tensor in payload.get('edge_risk', []) or []:
            if isinstance(tensor, torch.Tensor):
                arr = tensor.detach().cpu().float().reshape(-1).numpy()
                values.extend(arr[np.isfinite(arr)].tolist())
    return values


def rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    i = 0
    while i < values.size:
        j = i + 1
        while j < values.size and sorted_values[j] == sorted_values[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def correlation(x, y, method='pearson'):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    if method == 'spearman':
        x = rankdata(x)
        y = rankdata(y)
        if np.std(x) == 0 or np.std(y) == 0:
            return None
    return float(np.corrcoef(x, y)[0, 1])


def node_key(scene_name, timestep, node):
    return (str(scene_name), int(timestep), str(node.type), str(node.id))


def rule_flags_for_node_timestep(node, timestep):
    history = getattr(node, 'semantic_polygon_cached_history', None)
    if not isinstance(history, dict):
        return {}, []
    idx = int(timestep) - int(getattr(node, 'first_timestep', 0))
    node_types = [str(node.type)]
    flags = {}
    for key in RULE_KEYS:
        value = history.get(key)
        if value is None:
            flags[key] = None
            continue
        arr = np.asarray(value)
        if idx < 0 or idx >= arr.shape[0]:
            flags[key] = None
            continue
        item = arr[idx]
        if isinstance(item, np.generic):
            item = item.item()
        flags[key] = bool(item)
    return flags, node_types


def collect_prediction_rule_rows(config_path, checkpoint_path, device_name, num_samples):
    hyperparams = apply_runtime_defaults(load_hyperparams(config_path))
    data_dir = resolve_repo_path(hyperparams.get('data_dir', 'experiments/processed'))
    eval_path = os.path.join(data_dir, hyperparams.get('eval_data_dict', 'nuScenes_val_mini_full.pkl'))
    checkpoint_path = resolve_repo_path(checkpoint_path)

    device = torch.device(device_name if torch.cuda.is_available() or device_name == 'cpu' else 'cpu')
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

    results_dir = resolve_repo_path(os.path.join(hyperparams.get('results_dir', 'results'),
                                                 hyperparams.get('experiment_name', 'risk_field_attention')))
    registrar = ModelRegistrar(results_dir, device)
    trajectron = Trajectron(registrar, hyperparams, None, device)
    trajectron.set_environment(env)
    trajectron.set_annealing_params()
    registrar.load_models_from_path(checkpoint_path, strict=False)
    registrar.to(device)
    trajectron.set_risk_warmup_ratio(1.0)

    ph = hyperparams['prediction_horizon']
    max_hl = hyperparams['maximum_history_length']
    eval_batch_size = int(hyperparams.get('eval_batch_size', 32))
    prediction_rows = []
    rule_node_types = {key: set() for key in RULE_KEYS}

    with torch.no_grad():
        for scene in env.scenes:
            timesteps = scene.sample_timesteps(eval_batch_size, min_future_timesteps=ph)
            predictions = {}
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
                                           max_ht=max_hl,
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

                x = x_t.to(device)
                x_st_t = x_st_t.to(device)
                if robot_traj_st_t is not None:
                    robot_traj_st_t = robot_traj_st_t.to(device)
                if isinstance(map_data, torch.Tensor):
                    map_data = map_data.to(device)

                pred = model.predict(inputs=x,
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
                pred_np = pred.cpu().detach().numpy()
                for i, ts in enumerate(timesteps_o):
                    if ts not in predictions:
                        predictions[ts] = {}
                    predictions[ts][nodes[i]] = np.transpose(pred_np[:, [i]], (1, 0, 2, 3))

            prediction_dict, _, futures_dict = prediction_output_to_trajectories(predictions,
                                                                                scene.dt,
                                                                                max_hl,
                                                                                ph,
                                                                                prune_ph_to_future=True)
            for timestep in prediction_dict:
                for node in prediction_dict[timestep]:
                    ade_errors = compute_ade(prediction_dict[timestep][node],
                                             futures_dict[timestep][node])
                    fde_errors = compute_fde(prediction_dict[timestep][node],
                                             futures_dict[timestep][node])
                    ade = finite_array(ade_errors)
                    fde = finite_array(fde_errors)
                    if ade.size == 0 or fde.size == 0:
                        continue
                    flags, node_types = rule_flags_for_node_timestep(node, timestep)
                    for key, value in flags.items():
                        if value is not None:
                            rule_node_types[key].update(node_types)
                    prediction_rows.append({
                        'scene': str(scene.name),
                        'timestep': int(timestep),
                        'node_id': str(node.id),
                        'node_type': str(node.type),
                        'ADE': float(np.mean(ade)),
                        'FDE': float(np.mean(fde)),
                        'flags': flags,
                    })
    return prediction_rows, rule_node_types


def build_rule_tables(prediction_rows, rule_node_types):
    coverage_rows = []
    alignment_rows = []
    for rule in RULE_KEYS:
        applicable = []
        triggered = []
        ades = []
        fdes = []
        for row in prediction_rows:
            flag = row['flags'].get(rule)
            if flag is None:
                continue
            applicable.append(row)
            triggered.append(1.0 if flag else 0.0)
            ades.append(row['ADE'])
            fdes.append(row['FDE'])
        trig = np.asarray(triggered, dtype=float)
        ade = finite_array(ades)
        fde = finite_array(fdes)
        count = int(trig.size)
        trig_count = int(np.sum(trig)) if count else 0
        ratio = float(trig_count / count) if count else None
        coverage_rows.append({
            'rule': rule,
            'applicable_count': count,
            'trigger_count': trig_count,
            'trigger_ratio': ratio,
            'node_types': ';'.join(sorted(rule_node_types.get(rule, []))),
        })

        if count and ade.size == count and fde.size == count:
            mask = trig.astype(bool)
            ade_on = ade[mask]
            ade_off = ade[~mask]
            fde_on = fde[mask]
            fde_off = fde[~mask]
            mean_ade_on = float(np.mean(ade_on)) if ade_on.size else None
            mean_ade_off = float(np.mean(ade_off)) if ade_off.size else None
            mean_fde_on = float(np.mean(fde_on)) if fde_on.size else None
            mean_fde_off = float(np.mean(fde_off)) if fde_off.size else None
        else:
            mean_ade_on = mean_ade_off = mean_fde_on = mean_fde_off = None

        alignment_rows.append({
            'rule': rule,
            'applicable_count': count,
            'trigger_count': trig_count,
            'trigger_ratio': ratio,
            'mean_ADE_triggered': mean_ade_on,
            'mean_ADE_not_triggered': mean_ade_off,
            'delta_ADE': (
                float(mean_ade_on - mean_ade_off)
                if mean_ade_on is not None and mean_ade_off is not None else None
            ),
            'mean_FDE_triggered': mean_fde_on,
            'mean_FDE_not_triggered': mean_fde_off,
            'delta_FDE': (
                float(mean_fde_on - mean_fde_off)
                if mean_fde_on is not None and mean_fde_off is not None else None
            ),
            'pearson_ADE': correlation(trig, ade, 'pearson') if count and ade.size == count else None,
            'spearman_ADE': correlation(trig, ade, 'spearman') if count and ade.size == count else None,
            'pearson_FDE': correlation(trig, fde, 'pearson') if count and fde.size == count else None,
            'spearman_FDE': correlation(trig, fde, 'spearman') if count and fde.size == count else None,
        })
    return coverage_rows, alignment_rows


def build_report(component_rows, coverage_rows, alignment_rows, config, best_epoch):
    by_component = {row['component']: row for row in component_rows}
    sem = by_component.get('semantic_risk', {})
    dyn = by_component.get('dynamic_risk', {})
    prox = by_component.get('proximity_risk', {})
    field = by_component.get('risk_field', {})
    edge = by_component.get('edge_risk', {})

    dominant = sorted(
        [row for row in component_rows if row['component'].startswith('weighted_')],
        key=lambda row: row.get('weighted_mean') or 0,
        reverse=True,
    )
    top_alignment = sorted(
        [row for row in alignment_rows if row.get('delta_ADE') is not None],
        key=lambda row: abs(row.get('delta_ADE') or 0),
        reverse=True,
    )[:8]

    lines = [
        '# Risk Field Weight Audit',
        '',
        'This audit uses existing int_ee_me risk-field outputs/checkpoints/data only. No model training, semantic rule changes, heatmap generation, or pairwise proximity risk was performed.',
        '',
        '## Inputs',
        '',
        '- Risk-field config: `configs/train_risk_field_attention_int_ee_me_semantic_polygon_ped_lane_cached.json`',
        '- Node risk components: `results/risk_field_attention_int_ee_me_semantic_polygon_ped_lane_cached/risk_scores_eval.csv`',
        f'- Edge risk tensors: `attention_debug/epoch_{best_epoch}_*.pt`',
        '- Rule flags: cached `semantic_polygon_cached_history` fields in the semantic cached validation pkl.',
        '',
        '## Component Scale Summary',
        '',
        '| Component | Mean | Std | P50 | P90 | P95 | Max | Weight | Weighted Mean | Mean Share |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name in ['semantic_risk', 'dynamic_risk', 'proximity_risk', 'risk_field', 'edge_risk',
                 'weighted_semantic_contribution', 'weighted_dynamic_contribution',
                 'weighted_proximity_contribution']:
        row = by_component.get(name, {})
        lines.append(
            f"| {name} | {fmt(row.get('mean'))} | {fmt(row.get('std'))} | "
            f"{fmt(row.get('p50'))} | {fmt(row.get('p90'))} | {fmt(row.get('p95'))} | "
            f"{fmt(row.get('max'))} | {fmt(row.get('weight'))} | "
            f"{fmt(row.get('weighted_mean'))} | {fmt(row.get('mean_share_of_risk_field'))} |"
        )

    lines.extend([
        '',
        '## Semantic Rule Source Audit',
        '',
        '1. `R_sem` is loaded/reused from cached semantic context during training/evaluation for this experiment.',
        '2. For `semantic_rule_source = polygon_vehicle_pedestrian_lane_v1_cached`, AQM routes to `_polygon_cached_vehicle_pedestrian_lane_risk` in `trajectron/model/components/risk/anomaly_quantification.py`.',
        '3. The cache generation script is `scripts/precompute_polygon_pedestrian_lane_semantic_scores.py`.',
        '4. The cached scalar is stored as `semantic_score` / `semantic_score_polygon_cached`, with rule histories stored in `semantic_polygon_cached_history`.',
        '5. Vehicle semantic score is `vehicle_outside_drivable_ratio + risk_lane_aux_weight * vehicle_off_lane_aux_ratio` when lane aux is enabled. `risk_lane_aux_weight` is config-driven and currently `0.05`.',
        '6. Pedestrian semantic score is `ped_invalid_buffered_count / valid_count`, where `ped_invalid_buffered = on_vehicle_area and not on_ped_area_buffered`; the pedestrian buffer is config-driven via `pedestrian_semantic_buffer_m = 0.5`.',
        '7. The first-level risk fusion weights are config-driven: '
        f"`risk_semantic_weight={config.get('risk_semantic_weight')}`, "
        f"`risk_dynamic_weight={config.get('risk_dynamic_weight')}`, "
        f"`risk_proximity_weight={config.get('risk_proximity_weight')}`.",
        '',
        '## Coverage and Alignment Highlights',
        '',
        '| Rule | Trigger Ratio | Delta ADE | Delta FDE | Pearson ADE | Pearson FDE |',
        '|---|---:|---:|---:|---:|---:|',
    ])
    for row in top_alignment:
        lines.append(
            f"| {row['rule']} | {fmt(row.get('trigger_ratio'))} | {fmt(row.get('delta_ADE'))} | "
            f"{fmt(row.get('delta_FDE'))} | {fmt(row.get('pearson_ADE'))} | {fmt(row.get('pearson_FDE'))} |"
        )

    prox_share = by_component.get('weighted_proximity_contribution', {}).get('mean_share_of_risk_field')
    dyn_mean = dyn.get('mean')
    sem_ratio = sem.get('p50')
    lines.extend([
        '',
        '## Recommendations',
        '',
    ])
    if prox_share is not None and prox_share > 0.6:
        lines.append('- Proximity risk should be downweighted or normalized. Its weighted mean dominates the fused risk field, so the field is largely a proximity field under the current weights.')
    else:
        lines.append('- Proximity risk does not dominate by weighted mean in this audit, but still should be checked by percentile spread before further ablations.')
    if dyn_mean is not None and dyn_mean < 0.05:
        lines.append('- Dynamic risk should be normalized or recalibrated before fusion. Its raw scale is much smaller than proximity risk, so `w_dyn=0.4` does not translate into a comparable contribution.')
    else:
        lines.append('- Dynamic risk scale is not extremely small by mean, but percentile normalization may still make the fusion more interpretable.')
    if sem_ratio is not None and sem_ratio == 0:
        lines.append('- Semantic risk should be considered for rule-level reweighting or sparse-feature handling because its median is zero and the signal is sparse.')
    else:
        lines.append('- Semantic risk has nonzero central tendency, but rule-level coverage should guide any reweighting.')
    lines.extend([
        '- Percentile or robust normalization before fusion is recommended for a future experiment: normalize each component by validation-set p90 or p95, then clamp to `[0, 1]` before applying weights.',
        '',
        'Candidate future 5-epoch configs, chosen from scale/coverage rather than final ADE/FDE alone:',
        '',
        '1. `semantic=0.45, dynamic=0.45, proximity=0.10`, with current raw component scales.',
        '2. `semantic=0.50, dynamic=0.35, proximity=0.15`, with current raw component scales.',
        '3. `semantic=0.40, dynamic=0.40, proximity=0.20`, but with p90-normalized components before fusion.',
        '4. `semantic=0.55, dynamic=0.35, proximity=0.10`, plus rule-level semantic reweighting if the rule alignment table supports it.',
        '',
        'Do not interpret these as final weights; they are calibration candidates for future 5-epoch tests.',
    ])
    return '\n'.join(lines) + '\n'


def fmt(value):
    if value is None or value == '':
        return 'NA'
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(value):
        return 'NA'
    return f'{value:.6f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/train_risk_field_attention_int_ee_me_semantic_polygon_ped_lane_cached.json')
    parser.add_argument('--experiment_name', default='risk_field_attention_int_ee_me_semantic_polygon_ped_lane_cached')
    parser.add_argument('--checkpoint', default='checkpoints/risk_field_attention_int_ee_me_semantic_polygon_ped_lane_cached_best.pt')
    parser.add_argument('--output_dir', default='results/risk_field_weight_audit')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num_samples', type=int, default=20)
    args = parser.parse_args()

    output_dir = Path(resolve_repo_path(args.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_hyperparams(args.config)
    results_dir = Path(resolve_repo_path(os.path.join(config.get('results_dir', 'results'), args.experiment_name)))
    risk_csv = results_dir / 'risk_scores_eval.csv'
    best_eval = load_json(results_dir / 'best_eval.json')
    best_epoch = int(best_eval.get('epoch', 20))

    rows = read_csv_rows(risk_csv)
    semantic = [maybe_float(row.get('semantic_score')) for row in rows]
    dynamic = [maybe_float(row.get('dynamic_score')) for row in rows]
    proximity = [maybe_float(row.get('proximity_score')) for row in rows]
    risk_field = [maybe_float(row.get('risk_score')) for row in rows]
    semantic = [x for x in semantic if x is not None]
    dynamic = [x for x in dynamic if x is not None]
    proximity = [x for x in proximity if x is not None]
    risk_field = [x for x in risk_field if x is not None]
    risk_field_mean = float(np.mean(finite_array(risk_field))) if risk_field else None

    w_sem = float(config.get('risk_semantic_weight', 0.0))
    w_dyn = float(config.get('risk_dynamic_weight', 0.0))
    w_prox = float(config.get('risk_proximity_weight', 0.0))
    edge_risk = load_edge_risk_values(results_dir / 'attention_debug', best_epoch)

    component_rows = [
        stats_row('semantic_risk', semantic, source='risk_scores_eval.csv'),
        stats_row('dynamic_risk', dynamic, source='risk_scores_eval.csv'),
        stats_row('proximity_risk', proximity, source='risk_scores_eval.csv'),
        stats_row('risk_field', risk_field, source='risk_scores_eval.csv'),
        stats_row('edge_risk', edge_risk, source=f'attention_debug/epoch_{best_epoch}_*.pt'),
        stats_row('weighted_semantic_contribution', [w_sem * x for x in semantic],
                  weight=w_sem, risk_field_mean=risk_field_mean, source='computed'),
        stats_row('weighted_dynamic_contribution', [w_dyn * x for x in dynamic],
                  weight=w_dyn, risk_field_mean=risk_field_mean, source='computed'),
        stats_row('weighted_proximity_contribution', [w_prox * x for x in proximity],
                  weight=w_prox, risk_field_mean=risk_field_mean, source='computed'),
    ]

    prediction_rows, rule_node_types = collect_prediction_rule_rows(
        resolve_repo_path(args.config),
        resolve_repo_path(args.checkpoint),
        args.device,
        args.num_samples,
    )
    coverage_rows, alignment_rows = build_rule_tables(prediction_rows, rule_node_types)

    write_csv(output_dir / 'risk_component_scale_summary.csv', COMPONENT_FIELDS, component_rows)
    write_csv(output_dir / 'semantic_rule_coverage.csv', RULE_COVERAGE_FIELDS, coverage_rows)
    write_csv(output_dir / 'semantic_rule_error_alignment.csv', RULE_ALIGNMENT_FIELDS, alignment_rows)
    with open(output_dir / 'risk_component_scale_report.md', 'w', encoding='utf-8') as f:
        f.write(build_report(component_rows, coverage_rows, alignment_rows, config, best_epoch))

    print(f'Wrote {output_dir / "risk_component_scale_summary.csv"}')
    print(f'Wrote {output_dir / "semantic_rule_coverage.csv"}')
    print(f'Wrote {output_dir / "semantic_rule_error_alignment.csv"}')
    print(f'Wrote {output_dir / "risk_component_scale_report.md"}')


if __name__ == '__main__':
    main()
