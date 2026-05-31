import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
TRAJECTRON_ROOT = os.path.join(PROJECT_ROOT, 'trajectron')
if TRAJECTRON_ROOT not in sys.path:
    sys.path.insert(0, TRAJECTRON_ROOT)

from model.components.additive_attention import AdditiveAttention  # noqa: E402
from model.dataset import get_timesteps_data  # noqa: E402
from model.model_registrar import ModelRegistrar  # noqa: E402
from model.trajectron import Trajectron, unpack_batch  # noqa: E402

from evaluate_high_risk_metrics import (  # noqa: E402
    apply_runtime_defaults,
    load_environment,
    load_hyperparams,
    resolve_repo_path,
)


EXPERIMENTS = [
    {
        'label': 'baseline_int_ee_me',
        'config': 'configs/train_int_ee_me.json',
        'checkpoint': 'checkpoints/baseline_int_ee_me_best.pt',
    },
    {
        'label': 'risk_attention_only_int_ee_me_semantic_polygon_ped_lane_cached',
        'config': 'configs/train_risk_attention_only_int_ee_me_semantic_polygon_ped_lane_cached.json',
        'checkpoint': 'checkpoints/risk_attention_only_int_ee_me_semantic_polygon_ped_lane_cached_best.pt',
    },
    {
        'label': 'risk_field_attention_int_ee_me_semantic_polygon_ped_lane_cached',
        'config': 'configs/train_risk_field_attention_int_ee_me_semantic_polygon_ped_lane_cached.json',
        'checkpoint': 'checkpoints/risk_field_attention_int_ee_me_semantic_polygon_ped_lane_cached_best.pt',
    },
    {
        'label': 'risk_field_attention_centered_int_ee_me_semantic_polygon_ped_lane_cached',
        'config': 'configs/train_risk_field_attention_centered_int_ee_me_semantic_polygon_ped_lane_cached.json',
        'checkpoint': 'checkpoints/risk_field_attention_centered_int_ee_me_semantic_polygon_ped_lane_cached_best.pt',
    },
]


PER_SAMPLE_FIELDS = [
    'experiment',
    'attention_source',
    'node_type',
    'scene',
    'edge_type',
    'batch_index',
    'sample_index',
    'neighbor_count',
    'attention_alpha_max',
    'attention_entropy',
    'normalized_attention_entropy',
    'effective_neighbor_count',
    'top1_alpha',
    'top2_alpha',
    'top1_minus_top2',
    'risk_score_mean',
    'risk_bias_mean',
    'risk_bias_max',
    'edge_risk_mean',
    'edge_risk_attention_correlation',
]


SUMMARY_FIELDS = [
    'experiment',
    'attention_source',
    'num_samples',
    'num_samples_neighbor_ge2',
    'num_samples_neighbor_ge3',
    'mean_neighbor_count',
    'attention_alpha_max',
    'mean_alpha_max_neighbor_ge2',
    'mean_alpha_max_neighbor_ge3',
    'attention_entropy_mean',
    'normalized_attention_entropy_mean',
    'effective_neighbor_count_mean',
    'top1_alpha_mean',
    'top2_alpha_mean',
    'top1_minus_top2_mean',
    'collapse_rate_98_neighbor_ge2',
    'collapse_rate_98_neighbor_ge3',
    'risk_score_mean',
    'risk_bias_mean',
    'risk_bias_max',
    'edge_risk_mean',
    'edge_risk_attention_correlation',
    'record_on_point_training_calls',
    'note',
]


def finite_float(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def tensor_to_np(value):
    if not isinstance(value, torch.Tensor):
        return np.asarray([], dtype=float)
    arr = value.detach().cpu().float().reshape(-1).numpy()
    return arr[np.isfinite(arr)]


def correlation(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return None
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def attention_row(experiment,
                  attention_source,
                  node_type,
                  scene_name,
                  edge_type,
                  batch_index,
                  sample_index,
                  alpha,
                  risk=None,
                  risk_bias=None,
                  edge_risk=None):
    alpha = np.asarray(alpha, dtype=float).reshape(-1)
    alpha = alpha[np.isfinite(alpha)]
    if alpha.size == 0:
        return None

    alpha = np.clip(alpha, 0.0, 1.0)
    entropy = float(-np.sum(alpha * np.log(np.clip(alpha, 1e-12, 1.0))))
    neighbor_count = int(alpha.size)
    sorted_alpha = np.sort(alpha)[::-1]
    top1 = float(sorted_alpha[0])
    top2 = float(sorted_alpha[1]) if sorted_alpha.size > 1 else None
    normalized_entropy = (
        float(entropy / math.log(neighbor_count))
        if neighbor_count > 1 and math.log(neighbor_count) > 0
        else None
    )
    edge_corr = correlation(edge_risk, alpha) if edge_risk is not None else None

    return {
        'experiment': experiment,
        'attention_source': attention_source,
        'node_type': str(node_type),
        'scene': str(scene_name),
        'edge_type': str(edge_type),
        'batch_index': batch_index,
        'sample_index': sample_index,
        'neighbor_count': neighbor_count,
        'attention_alpha_max': top1,
        'attention_entropy': entropy,
        'normalized_attention_entropy': normalized_entropy,
        'effective_neighbor_count': float(math.exp(entropy)),
        'top1_alpha': top1,
        'top2_alpha': top2,
        'top1_minus_top2': float(top1 - top2) if top2 is not None else None,
        'risk_score_mean': finite_float(np.mean(risk)) if risk is not None and len(risk) else None,
        'risk_bias_mean': finite_float(np.mean(risk_bias)) if risk_bias is not None and len(risk_bias) else None,
        'risk_bias_max': finite_float(np.max(risk_bias)) if risk_bias is not None and len(risk_bias) else None,
        'edge_risk_mean': finite_float(np.mean(edge_risk)) if edge_risk is not None and len(edge_risk) else None,
        'edge_risk_attention_correlation': edge_corr,
    }


def write_csv(path, fields, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def summarize_rows(rows, experiment, attention_source, note, record_calls):
    subset = [row for row in rows
              if row['experiment'] == experiment and row['attention_source'] == attention_source]
    if not subset:
        return {
            'experiment': experiment,
            'attention_source': attention_source,
            'num_samples': 0,
            'record_on_point_training_calls': record_calls,
            'note': note,
        }

    def values(key, pred=None):
        selected = subset if pred is None else [row for row in subset if pred(row)]
        arr = np.asarray([row.get(key) for row in selected if row.get(key) is not None], dtype=float)
        return arr[np.isfinite(arr)]

    ge2 = lambda row: int(row['neighbor_count']) >= 2
    ge3 = lambda row: int(row['neighbor_count']) >= 3
    alpha_ge2 = values('attention_alpha_max', ge2)
    alpha_ge3 = values('attention_alpha_max', ge3)

    def mean_or_none(key, pred=None):
        arr = values(key, pred)
        return finite_float(np.mean(arr)) if arr.size else None

    def max_or_none(key, pred=None):
        arr = values(key, pred)
        return finite_float(np.max(arr)) if arr.size else None

    return {
        'experiment': experiment,
        'attention_source': attention_source,
        'num_samples': len(subset),
        'num_samples_neighbor_ge2': int(sum(1 for row in subset if ge2(row))),
        'num_samples_neighbor_ge3': int(sum(1 for row in subset if ge3(row))),
        'mean_neighbor_count': mean_or_none('neighbor_count'),
        'attention_alpha_max': max_or_none('attention_alpha_max'),
        'mean_alpha_max_neighbor_ge2': mean_or_none('attention_alpha_max', ge2),
        'mean_alpha_max_neighbor_ge3': mean_or_none('attention_alpha_max', ge3),
        'attention_entropy_mean': mean_or_none('attention_entropy'),
        'normalized_attention_entropy_mean': mean_or_none('normalized_attention_entropy'),
        'effective_neighbor_count_mean': mean_or_none('effective_neighbor_count'),
        'top1_alpha_mean': mean_or_none('top1_alpha'),
        'top2_alpha_mean': mean_or_none('top2_alpha'),
        'top1_minus_top2_mean': mean_or_none('top1_minus_top2'),
        'collapse_rate_98_neighbor_ge2': (
            finite_float(np.mean(alpha_ge2 > 0.98)) if alpha_ge2.size else None
        ),
        'collapse_rate_98_neighbor_ge3': (
            finite_float(np.mean(alpha_ge3 > 0.98)) if alpha_ge3.size else None
        ),
        'risk_score_mean': mean_or_none('risk_score_mean'),
        'risk_bias_mean': mean_or_none('risk_bias_mean'),
        'risk_bias_max': max_or_none('risk_bias_max'),
        'edge_risk_mean': mean_or_none('edge_risk_mean'),
        'edge_risk_attention_correlation': mean_or_none('edge_risk_attention_correlation'),
        'record_on_point_training_calls': record_calls,
        'note': note,
    }


def install_additive_attention_hooks(trajectron, collector):
    handles = []
    for node_type, model in trajectron.node_models_dict.items():
        for name, module in model.node_modules.items():
            if isinstance(module, AdditiveAttention) and str(name).endswith('/edge_influence_encoder'):
                def hook(_module, _inputs, output, node_type=node_type, name=name):
                    if not isinstance(output, tuple) or len(output) < 2:
                        return
                    attention = output[1]
                    if isinstance(attention, torch.Tensor):
                        collector.append((str(node_type), str(name), attention.detach().cpu()))
                handles.append(module.register_forward_hook(hook))
    return handles


def collect_additive_rows(experiment, scene_name, batch_index, collector, start_index):
    rows = []
    sample_index = start_index
    for node_type, name, attention in collector:
        arr = attention.float().numpy()
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.ndim != 2:
            continue
        for i in range(arr.shape[0]):
            row = attention_row(experiment,
                                'baseline_edge_influence_attention',
                                node_type,
                                scene_name,
                                name,
                                batch_index,
                                sample_index,
                                arr[i])
            if row is not None:
                rows.append(row)
                sample_index += 1
    return rows, sample_index


def collect_risk_rows(experiment, scene_name, batch_index, trajectron, start_index):
    rows = []
    sample_index = start_index
    for node_type, model in trajectron.node_models_dict.items():
        debug_by_edge = getattr(model, 'last_risk_debug', None) or {}
        for edge_type, payload in debug_by_edge.items():
            attentions = payload.get('attention_weights', []) or []
            risks = payload.get('source_risk_score', []) or []
            biases = payload.get('risk_bias', []) or []
            edge_risks = payload.get('edge_risk', []) or []
            for idx, alpha_tensor in enumerate(attentions):
                alpha = tensor_to_np(alpha_tensor)
                risk = tensor_to_np(risks[idx]) if idx < len(risks) else None
                risk_bias = tensor_to_np(biases[idx]) if idx < len(biases) else None
                edge_risk = tensor_to_np(edge_risks[idx]) if idx < len(edge_risks) else None
                row = attention_row(experiment,
                                    'risk_neighbor_attention',
                                    node_type,
                                    scene_name,
                                    edge_type,
                                    batch_index,
                                    sample_index,
                                    alpha,
                                    risk=risk,
                                    risk_bias=risk_bias,
                                    edge_risk=edge_risk)
                if row is not None:
                    rows.append(row)
                    sample_index += 1
    return rows, sample_index


def load_model(exp, device):
    config = resolve_repo_path(exp['config'])
    hyperparams = apply_runtime_defaults(load_hyperparams(config))
    data_dir = resolve_repo_path(hyperparams.get('data_dir', 'experiments/processed'))
    eval_path = os.path.join(data_dir, hyperparams.get('eval_data_dict', 'nuScenes_val_mini_full.pkl'))
    checkpoint = resolve_repo_path(exp['checkpoint'])
    if not os.path.exists(eval_path):
        raise FileNotFoundError(f'eval data not found: {eval_path}')
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f'checkpoint not found: {checkpoint}')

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
                                                 hyperparams.get('experiment_name', exp['label'])))
    registrar = ModelRegistrar(results_dir, device)
    trajectron = Trajectron(registrar, hyperparams, None, device)
    trajectron.set_environment(env)
    trajectron.set_annealing_params()
    registrar.load_models_from_path(checkpoint, strict=False)
    registrar.to(device)
    trajectron.set_risk_warmup_ratio(1.0)
    return hyperparams, env, trajectron


def run_experiment(exp, args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    hyperparams, env, trajectron = load_model(exp, device)
    use_risk_attention = bool(hyperparams.get('use_risk_attention', False))
    scenes = env.scenes[:args.max_scenes] if args.max_scenes is not None else env.scenes
    ph = hyperparams['prediction_horizon']
    max_hl = hyperparams['maximum_history_length']
    eval_batch_size = args.eval_batch_size or int(hyperparams.get('eval_batch_size', 32))

    additive_collector = []
    handles = []
    if not use_risk_attention:
        handles = install_additive_attention_hooks(trajectron, additive_collector)

    rows = []
    sample_index = 0
    batch_index = 0
    with torch.no_grad():
        for scene in scenes:
            timesteps = scene.sample_timesteps(eval_batch_size, min_future_timesteps=ph)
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
                batch_data, _nodes, _timesteps_o = batch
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

                additive_collector.clear()
                model.predict(inputs=x,
                              inputs_st=x_st_t,
                              first_history_indices=first_history_index,
                              neighbors=neighbors_data_st,
                              neighbors_edge_value=neighbors_edge_value,
                              robot=robot_traj_st_t,
                              map=map_data,
                              semantic_context=semantic_context,
                              prediction_horizon=ph,
                              num_samples=args.num_samples,
                              z_mode=False,
                              gmm_mode=False,
                              full_dist=False,
                              all_z_sep=False)

                if use_risk_attention:
                    new_rows, sample_index = collect_risk_rows(exp['label'],
                                                               scene.name,
                                                               batch_index,
                                                               trajectron,
                                                               sample_index)
                else:
                    new_rows, sample_index = collect_additive_rows(exp['label'],
                                                                   scene.name,
                                                                   batch_index,
                                                                   additive_collector,
                                                                   sample_index)
                rows.extend(new_rows)
                batch_index += 1

    for handle in handles:
        handle.remove()

    record_calls = None
    try:
        model_records = []
        for model in trajectron.node_models_dict.values():
            debug = getattr(model, 'last_aqm_debug', None) or {}
            if debug.get('record_on_point_training_calls') is not None:
                model_records.append(debug.get('record_on_point_training_calls'))
        if model_records:
            record_calls = int(max(model_records))
    except Exception:  # noqa: BLE001
        record_calls = None

    if not use_risk_attention:
        note = 'Plain baseline: attention is edge-influence attention over encoded edge types, not risk neighbor attention.'
        source = 'baseline_edge_influence_attention'
    else:
        note = 'Risk model: attention is target-centric risk-aware neighbor attention.'
        source = 'risk_neighbor_attention'
    summary = summarize_rows(rows,
                             exp['label'],
                             source,
                             note,
                             0 if record_calls == 0 else record_calls)
    return rows, summary


def build_report(summary_rows):
    lines = [
        '# Attention Diagnostics',
        '',
        'This report compares existing best checkpoints without modifying training code.',
        '',
        'Interpretation notes:',
        '- `baseline_int_ee_me` does not use the risk-aware neighbor attention module. Its reported attention is the original edge-influence attention over encoded edge types, so it is useful as a baseline sharpness check but is not a perfect neighbor-level equivalent.',
        '- Risk models report target-centric neighbor attention from `RiskAwareGraphAttention`.',
        '- `collapse_rate_98` is the fraction of attention groups whose top attention weight is greater than `0.98`.',
        '',
        '## Summary',
        '',
        '| Experiment | Source | Samples | Mean Neighbor Count | Alpha Max | Mean Alpha Max >=2 | Mean Alpha Max >=3 | Entropy | Norm Entropy | Effective Neighbors | Collapse >=2 | Collapse >=3 | Risk Bias Mean | Risk Bias Max | Edge Risk Mean | record_on_point_calls |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in summary_rows:
        lines.append(
            '| {experiment} | {attention_source} | {num_samples} | {mean_neighbor_count} | '
            '{attention_alpha_max} | {mean_alpha_max_neighbor_ge2} | {mean_alpha_max_neighbor_ge3} | '
            '{attention_entropy_mean} | {normalized_attention_entropy_mean} | '
            '{effective_neighbor_count_mean} | {collapse_rate_98_neighbor_ge2} | '
            '{collapse_rate_98_neighbor_ge3} | {risk_bias_mean} | {risk_bias_max} | '
            '{edge_risk_mean} | {record_on_point_training_calls} |'.format(
                **{k: format_value(v) for k, v in row.items()}
            )
        )

    baseline = next((r for r in summary_rows if r['experiment'] == 'baseline_int_ee_me'), None)
    risk_only = next((r for r in summary_rows if r['experiment'].startswith('risk_attention_only')), None)
    risk_field = next((r for r in summary_rows if r['experiment'].startswith('risk_field_attention')), None)

    lines.extend(['', '## Interpretation', ''])
    if baseline:
        lines.append(
            '- Plain baseline attention is available only as edge-influence attention, not neighbor-level risk attention.'
        )
        if baseline.get('collapse_rate_98_neighbor_ge3') is not None:
            lines.append(
                f"- Baseline edge-influence collapse rate for count>=3 is `{format_value(baseline.get('collapse_rate_98_neighbor_ge3'))}`."
            )
    if risk_only and risk_field:
        lines.append(
            f"- Risk-attention-only neighbor collapse rate for count>=3 is `{format_value(risk_only.get('collapse_rate_98_neighbor_ge3'))}`."
        )
        lines.append(
            f"- Risk-field neighbor collapse rate for count>=3 is `{format_value(risk_field.get('collapse_rate_98_neighbor_ge3'))}`."
        )
        ro = risk_only.get('collapse_rate_98_neighbor_ge3')
        rf = risk_field.get('collapse_rate_98_neighbor_ge3')
        if ro is not None and rf is not None:
            if rf > ro:
                lines.append('- Risk-field attention is sharper than risk-attention-only on the neighbor-level diagnostic.')
            elif rf < ro:
                lines.append('- Risk-field attention is less collapsed than risk-attention-only on the neighbor-level diagnostic.')
            else:
                lines.append('- Risk-field and risk-attention-only have the same count>=3 collapse rate in this diagnostic.')
    lines.append('')
    return '\n'.join(lines)


def format_value(value):
    if value is None:
        return 'NA'
    if isinstance(value, float):
        if not math.isfinite(value):
            return 'NA'
        return f'{value:.6f}'
    return str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', default=os.path.join('results', 'attention_diagnostics'))
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--eval_batch_size', type=int, default=None)
    parser.add_argument('--num_samples', type=int, default=1)
    parser.add_argument('--max_scenes', type=int, default=None)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    output_dir = resolve_repo_path(args.output_dir)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    all_rows = []
    summary_rows = []
    for exp in EXPERIMENTS:
        print(f'Running attention diagnostics for {exp["label"]}')
        rows, summary = run_experiment(exp, args)
        all_rows.extend(rows)
        summary_rows.append(summary)

    per_sample_path = os.path.join(output_dir, 'attention_diagnostics_per_sample.csv')
    summary_path = os.path.join(output_dir, 'attention_diagnostics_summary.csv')
    report_path = os.path.join(output_dir, 'attention_diagnostics_report.md')
    write_csv(per_sample_path, PER_SAMPLE_FIELDS, all_rows)
    write_csv(summary_path, SUMMARY_FIELDS, summary_rows)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(build_report(summary_rows))

    print(f'Wrote per-sample diagnostics: {per_sample_path}')
    print(f'Wrote summary diagnostics: {summary_path}')
    print(f'Wrote report: {report_path}')


if __name__ == '__main__':
    main()
