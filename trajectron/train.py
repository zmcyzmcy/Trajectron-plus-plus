import torch
from torch import nn, optim, utils
import numpy as np
import os
import sys
import time
import dill
import json
import csv
import random
import pathlib
import warnings
import re
from tqdm import tqdm
import visualization
import evaluation
import matplotlib.pyplot as plt
from argument_parser import args
from model.trajectron import Trajectron
from model.model_registrar import ModelRegistrar
from model.model_utils import cyclical_lr
from model.dataset import EnvironmentDataset, collate
from tensorboardX import SummaryWriter
# torch.autograd.set_detect_anomaly(True)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def resolve_repo_path(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path

    cwd_path = os.path.abspath(path)
    if os.path.exists(cwd_path):
        return cwd_path

    repo_path = os.path.abspath(os.path.join(PROJECT_ROOT, path))
    if os.path.exists(repo_path):
        return repo_path

    return cwd_path


def default_config_path():
    root_config = os.path.join(PROJECT_ROOT, 'config', 'config.json')
    old_config = os.path.abspath(os.path.join(os.getcwd(), '..', 'config', 'config.json'))
    if os.path.exists(root_config):
        return root_config
    return old_config


def choose_config_path():
    if args.config is not None and args.conf is not None:
        print('[Config Warning] Both --config and --conf were provided; using --config.')
    if args.config is not None:
        return resolve_repo_path(args.config)
    if args.conf is not None:
        return resolve_repo_path(args.conf)
    return default_config_path()


def load_hyperparams(config_path):
    with open(config_path, 'r', encoding='utf-8') as conf_json:
        hyperparams = json.load(conf_json)
    base_config = hyperparams.pop('base_config', None)
    if base_config is None:
        return hyperparams

    base_path = resolve_repo_path(base_config)
    if not os.path.exists(base_path):
        base_path = os.path.abspath(os.path.join(os.path.dirname(config_path), base_config))
    if not os.path.exists(base_path):
        raise FileNotFoundError(f'base_config not found: {base_config}')

    base_hyperparams = load_hyperparams(base_path)
    base_hyperparams.update(hyperparams)
    base_hyperparams['base_config'] = base_path
    return base_hyperparams


def get_period(value, default_value):
    if value is None:
        value = default_value
    if value is None or int(value) <= 0:
        return None
    return int(value)


def tensor_scalar(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().mean().item())
    return float(np.asarray(value).mean())


def csv_value(value):
    return 'NA' if value is None else value


AQM_COMPONENT_FIELDS = [
    'semantic_score_min',
    'semantic_score_max',
    'semantic_score_mean',
    'semantic_score_std',
    'semantic_score_nonfinite_count',
    'dynamic_score_min',
    'dynamic_score_max',
    'dynamic_score_mean',
    'dynamic_score_std',
    'dynamic_score_nonfinite_count',
    'proximity_score_min',
    'proximity_score_max',
    'proximity_score_mean',
    'proximity_score_std',
    'proximity_score_nonfinite_count',
    'risk_score_nonfinite_count',
]

AQM_EXTRA_DEBUG_FIELDS = [
    'semantic_rule_source',
    'semantic_score_all_zero_reason',
    'record_on_point_training_calls',
    'polygon_cached_score_used_count',
    'vehicle_cached_score_used_count',
    'pedestrian_cached_score_used_count',
    'missing_polygon_cached_score_count',
    'polygon_vehicle_checked_count',
    'polygon_vehicle_outside_count',
    'polygon_vehicle_outside_ratio',
    'polygon_semantic_fallback_ratio',
    'pedestrian_checked_count',
    'pedestrian_invalid_count',
    'pedestrian_invalid_ratio',
    'pedestrian_unknown_area_count',
    'pedestrian_unknown_area_ratio',
    'pedestrian_semantic_score_mean',
    'pedestrian_semantic_score_max',
    'pedestrian_semantic_score_nonzero_ratio',
    'pedestrian_buffer_recovered_points',
    'pedestrian_buffer_recovered_ratio',
    'vehicle_lane_aux_valid_count',
    'vehicle_off_lane_aux_count',
    'vehicle_off_lane_aux_ratio',
    'lane_aux_score_mean',
    'lane_aux_score_nonzero_ratio',
    'semantic_weight_risk_lane_aux_weight',
    'semantic_weight_ped_vehicle_area_weight',
    'semantic_weight_ped_invalid_buffered_weight',
    'semantic_weight_ped_unknown_weight',
    'calibrated_score_total_queries',
    'calibrated_score_hits',
    'calibrated_score_misses',
    'calibrated_score_hit_rate',
    'fallback_to_raw_count',
]


def flatten_debug_values(values):
    flat = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().reshape(-1)
            if tensor.numel() > 0:
                flat.append(tensor)
    if len(flat) == 0:
        return None
    return torch.cat(flat, dim=0)


def safe_stats(tensor):
    if tensor is None:
        return None, None, None, None
    tensor = tensor.detach().float().cpu().reshape(-1)
    tensor = tensor[torch.isfinite(tensor)]
    if tensor.numel() == 0:
        return None, None, None, None
    return (float(torch.min(tensor).item()),
            float(torch.max(tensor).item()),
            float(torch.mean(tensor).item()),
            float(torch.std(tensor, unbiased=False).item()))


def safe_quantile(tensor, q):
    if tensor is None:
        return None
    tensor = tensor.detach().float().cpu().reshape(-1)
    tensor = tensor[torch.isfinite(tensor)]
    if tensor.numel() == 0:
        return None
    return float(torch.quantile(tensor, float(q)).item())


def safe_corr(x, y):
    if x is None or y is None:
        return None
    x = x.detach().float().cpu().reshape(-1)
    y = y.detach().float().cpu().reshape(-1)
    if x.numel() != y.numel() or x.numel() <= 1:
        return None
    mask = torch.isfinite(x) & torch.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.numel() <= 1:
        return None
    if torch.std(x, unbiased=False) <= 0 or torch.std(y, unbiased=False) <= 0:
        return None
    corr = torch.corrcoef(torch.stack((x, y)))[0, 1]
    return float(corr.item()) if torch.isfinite(corr) else None


def collect_risk_debug(trajectron, hyperparams):
    stats = {
        'risk_score_min': None,
        'risk_score_max': None,
        'risk_score_mean': None,
        'risk_score_std': None,
        'high_risk_ratio': None,
        'gamma': None,
        'risk_bias_min': None,
        'risk_bias_max': None,
        'risk_bias_mean': None,
        'legacy_bias_mean': None,
        'legacy_bias_max': None,
        'gated_bias_mean': None,
        'gated_bias_max': None,
        'risk_gate_mean': None,
        'risk_gate_std': None,
        'risk_gate_min': None,
        'risk_gate_max': None,
        'risk_gate_p10': None,
        'risk_gate_p50': None,
        'risk_gate_p90': None,
        'risk_gate_scale_mean': None,
        'risk_gate_scale_std': None,
        'risk_gate_scale_min': None,
        'risk_gate_scale_max': None,
        'risk_gate_scale_p10': None,
        'risk_gate_scale_p50': None,
        'risk_gate_scale_p90': None,
        'risk_gate_delta_mean': None,
        'risk_gate_delta_std': None,
        'risk_gate_delta_min': None,
        'risk_gate_delta_max': None,
        'risk_gate_feature_dim': None,
        'risk_gate_feature_fallback_used': None,
        'risk_gate_source_risk_corr': None,
        'risk_gate_semantic_risk_corr': None,
        'risk_gate_dynamic_risk_corr': None,
        'risk_gate_proximity_risk_corr': None,
        'attention_alpha_min': None,
        'attention_alpha_max': None,
        'attention_alpha_mean': None,
        'attention_risk_correlation': None,
        'risk_field_mean': None,
        'risk_field_max': None,
        'edge_risk_mean': None,
        'edge_risk_max': None,
        'risk_attention_beta_eff': None,
        'risk_sem_mean': None,
        'risk_sem_max': None,
        'risk_dyn_mean': None,
        'risk_dyn_max': None,
        'risk_prox_mean': None,
        'risk_prox_max': None,
        'weighted_semantic_mean': None,
        'weighted_dynamic_mean': None,
        'weighted_proximity_mean': None,
        'weighted_semantic_share': None,
        'weighted_dynamic_share': None,
        'weighted_proximity_share': None,
        'semantic_risk_enabled': bool(hyperparams.get('use_risk_module', False)
                                      and float(hyperparams.get('risk_semantic_weight', 0.0)) > 0.0),
        'semantic_risk_fallback_ratio': None,
    }
    for field in AQM_COMPONENT_FIELDS:
        stats[field] = None if not field.endswith('_nonfinite_count') else 0
    for field in AQM_EXTRA_DEBUG_FIELDS:
        stats[field] = 0 if field.endswith('_count') or field == 'record_on_point_training_calls' else None

    if not hyperparams.get('use_risk_module', False):
        stats['semantic_risk_fallback_ratio'] = 0.0
        for field in AQM_COMPONENT_FIELDS:
            stats[field] = None
        for field in AQM_EXTRA_DEBUG_FIELDS:
            stats[field] = None
        return stats

    risk_tensors = []
    risk_field_tensors = []
    component_tensors = {
        'semantic_score': [],
        'dynamic_score': [],
        'proximity_score': [],
    }
    contribution_tensors = {
        'weighted_semantic_contribution': [],
        'weighted_dynamic_contribution': [],
        'weighted_proximity_contribution': [],
    }
    component_nonfinite_counts = {
        'semantic_score': 0,
        'dynamic_score': 0,
        'proximity_score': 0,
        'risk_score': 0,
    }
    alpha_tensors = []
    source_risk_tensors = []
    risk_bias_tensors = []
    legacy_bias_tensors = []
    gated_bias_tensors = []
    risk_gate_tensors = []
    risk_gate_scale_tensors = []
    risk_gate_delta_tensors = []
    risk_gate_feature_tensors = []
    edge_risk_tensors = []
    gamma_values = []
    beta_eff_values = []
    gate_feature_dims = []
    gate_feature_fallback_values = []
    semantic_fallback_values = []
    polygon_fallback_values = []
    semantic_rule_sources = []
    semantic_all_zero_reasons = []
    extra_count_fields = {
        'record_on_point_training_calls': 0,
        'polygon_cached_score_used_count': 0,
        'vehicle_cached_score_used_count': 0,
        'pedestrian_cached_score_used_count': 0,
        'missing_polygon_cached_score_count': 0,
        'polygon_vehicle_checked_count': 0,
        'polygon_vehicle_outside_count': 0,
        'pedestrian_checked_count': 0,
        'pedestrian_invalid_count': 0,
        'pedestrian_unknown_area_count': 0,
        'pedestrian_buffer_recovered_points': 0,
        'vehicle_lane_aux_valid_count': 0,
        'vehicle_off_lane_aux_count': 0,
        'calibrated_score_total_queries': 0,
        'calibrated_score_hits': 0,
        'calibrated_score_misses': 0,
        'fallback_to_raw_count': 0,
    }
    polygon_ratio_values = []
    scalar_debug_values = {
        'pedestrian_invalid_ratio': [],
        'pedestrian_unknown_area_ratio': [],
        'pedestrian_semantic_score_mean': [],
        'pedestrian_semantic_score_max': [],
        'pedestrian_semantic_score_nonzero_ratio': [],
        'pedestrian_buffer_recovered_ratio': [],
        'vehicle_off_lane_aux_ratio': [],
        'lane_aux_score_mean': [],
        'lane_aux_score_nonzero_ratio': [],
        'calibrated_score_hit_rate': [],
    }

    for model in trajectron.node_models_dict.values():
        risk_scores = getattr(model, 'risk_scores', None)
        if isinstance(risk_scores, torch.Tensor):
            risk_scores = torch.nan_to_num(risk_scores.detach(), nan=0.0, posinf=1.0, neginf=0.0)
            risk_tensors.append(risk_scores.cpu().reshape(-1))

        aqm_debug = getattr(model, 'last_aqm_debug', None) or {}
        risk_field_score = aqm_debug.get('risk_field_score', None)
        if isinstance(risk_field_score, torch.Tensor):
            risk_field_tensors.append(risk_field_score.detach().cpu().reshape(-1))
        if aqm_debug.get('semantic_rule_source') is not None:
            semantic_rule_sources.append(str(aqm_debug.get('semantic_rule_source')))
        if aqm_debug.get('semantic_score_all_zero_reason') is not None:
            semantic_all_zero_reasons.append(str(aqm_debug.get('semantic_score_all_zero_reason')))
        if aqm_debug.get('semantic_risk_fallback_ratio') is not None:
            semantic_fallback_values.append(float(aqm_debug.get('semantic_risk_fallback_ratio')))
        if aqm_debug.get('polygon_semantic_fallback_ratio') is not None:
            polygon_fallback_values.append(float(aqm_debug.get('polygon_semantic_fallback_ratio')))
        if aqm_debug.get('polygon_vehicle_outside_ratio') is not None:
            polygon_ratio_values.append(float(aqm_debug.get('polygon_vehicle_outside_ratio')))
        for scalar_field, values in scalar_debug_values.items():
            if aqm_debug.get(scalar_field) is not None:
                values.append(float(aqm_debug.get(scalar_field)))
        for extra_field in extra_count_fields:
            extra_count_fields[extra_field] += int(aqm_debug.get(extra_field, 0) or 0)
        for component_name in component_tensors:
            component_value = aqm_debug.get(component_name, None)
            if isinstance(component_value, torch.Tensor):
                component_tensors[component_name].append(component_value.detach().cpu().reshape(-1))
            component_nonfinite_counts[component_name] += int(aqm_debug.get(f'{component_name}_nonfinite_count', 0) or 0)
        component_nonfinite_counts['risk_score'] += int(aqm_debug.get('risk_score_nonfinite_count', 0) or 0)
        for contribution_name in contribution_tensors:
            contribution_value = aqm_debug.get(contribution_name, None)
            if isinstance(contribution_value, torch.Tensor):
                contribution_tensors[contribution_name].append(
                    contribution_value.detach().cpu().reshape(-1)
                )

        last_risk_debug = getattr(model, 'last_risk_debug', None) or {}
        for debug in last_risk_debug.values():
            if debug is None:
                continue
            alpha = flatten_debug_values(debug.get('attention_weights', []))
            source_risk = flatten_debug_values(debug.get('source_risk_score', []))
            risk_bias = flatten_debug_values(debug.get('risk_bias', []))
            legacy_bias = flatten_debug_values(debug.get('legacy_bias', []))
            gated_bias = flatten_debug_values(debug.get('gated_bias', []))
            risk_gate = flatten_debug_values(debug.get('risk_gate', []))
            risk_gate_scale = flatten_debug_values(debug.get('risk_gate_scale', []))
            risk_gate_delta = flatten_debug_values(debug.get('risk_gate_delta', []))
            gate_features_raw = debug.get('risk_gate_features', [])
            edge_risk = flatten_debug_values(debug.get('edge_risk', []))
            if alpha is not None:
                alpha_tensors.append(alpha)
            if source_risk is not None:
                source_risk_tensors.append(source_risk)
            if risk_bias is not None:
                risk_bias_tensors.append(risk_bias)
            if legacy_bias is not None:
                legacy_bias_tensors.append(legacy_bias)
            if gated_bias is not None:
                gated_bias_tensors.append(gated_bias)
            if risk_gate is not None:
                risk_gate_tensors.append(risk_gate)
            if risk_gate_scale is not None:
                risk_gate_scale_tensors.append(risk_gate_scale)
            if risk_gate_delta is not None:
                risk_gate_delta_tensors.append(risk_gate_delta)
            for gate_features in gate_features_raw:
                if isinstance(gate_features, torch.Tensor):
                    gate_features = gate_features.detach().cpu()
                    if gate_features.ndim == 1:
                        gate_features = gate_features.unsqueeze(-1)
                    if gate_features.ndim == 2 and gate_features.shape[0] > 0:
                        risk_gate_feature_tensors.append(gate_features)
            if edge_risk is not None:
                edge_risk_tensors.append(edge_risk)
            if debug.get('gamma') is not None:
                gamma_values.append(float(debug['gamma']))
            if debug.get('risk_attention_beta_eff') is not None:
                beta_eff_values.append(float(debug['risk_attention_beta_eff']))
            if debug.get('risk_gate_feature_dim') is not None:
                gate_feature_dims.append(int(debug['risk_gate_feature_dim']))
            if debug.get('risk_gate_feature_fallback_used') is not None:
                gate_feature_fallback_values.append(bool(debug['risk_gate_feature_fallback_used']))

    all_risk = torch.cat(risk_tensors, dim=0) if len(risk_tensors) > 0 else None
    r_min, r_max, r_mean, r_std = safe_stats(all_risk)
    stats['risk_score_min'] = r_min
    stats['risk_score_max'] = r_max
    stats['risk_score_mean'] = r_mean
    stats['risk_score_std'] = r_std
    stats['risk_score_nonfinite_count'] = component_nonfinite_counts['risk_score']
    if all_risk is not None and all_risk.numel() > 0:
        threshold = float(hyperparams.get('high_risk_threshold', 0.5))
        stats['high_risk_ratio'] = float(torch.mean((all_risk > threshold).float()).item())
        if not torch.isfinite(all_risk).all():
            print('[Risk Warning] risk_score contains NaN/inf; non-finite values are treated as 0 in debug stats.')
        if torch.allclose(all_risk, torch.zeros_like(all_risk)):
            print('[Risk Warning] all risk scores are 0. Check AQM thresholds or data state dimensions.')
        if torch.all(all_risk > 0.98):
            print('[Risk Warning] nearly all risk scores are close to 1. Check AQM weights/thresholds.')

    for component_name, tensors in component_tensors.items():
        all_component = torch.cat(tensors, dim=0) if len(tensors) > 0 else None
        c_min, c_max, c_mean, c_std = safe_stats(all_component)
        stats[f'{component_name}_min'] = c_min
        stats[f'{component_name}_max'] = c_max
        stats[f'{component_name}_mean'] = c_mean
        stats[f'{component_name}_std'] = c_std
        stats[f'{component_name}_nonfinite_count'] = component_nonfinite_counts[component_name]

    stats['risk_sem_mean'] = stats['semantic_score_mean']
    stats['risk_sem_max'] = stats['semantic_score_max']
    stats['risk_dyn_mean'] = stats['dynamic_score_mean']
    stats['risk_dyn_max'] = stats['dynamic_score_max']
    stats['risk_prox_mean'] = stats['proximity_score_mean']
    stats['risk_prox_max'] = stats['proximity_score_max']

    all_risk_field = torch.cat(risk_field_tensors, dim=0) if len(risk_field_tensors) > 0 else None
    _, field_max, field_mean, _ = safe_stats(all_risk_field)
    stats['risk_field_mean'] = field_mean
    stats['risk_field_max'] = field_max

    contribution_mean_names = {
        'weighted_semantic_contribution': 'weighted_semantic_mean',
        'weighted_dynamic_contribution': 'weighted_dynamic_mean',
        'weighted_proximity_contribution': 'weighted_proximity_mean',
    }
    contribution_share_names = {
        'weighted_semantic_contribution': 'weighted_semantic_share',
        'weighted_dynamic_contribution': 'weighted_dynamic_share',
        'weighted_proximity_contribution': 'weighted_proximity_share',
    }
    for contribution_name, tensors in contribution_tensors.items():
        all_contribution = torch.cat(tensors, dim=0) if len(tensors) > 0 else None
        _, _, contribution_mean, _ = safe_stats(all_contribution)
        stats[contribution_mean_names[contribution_name]] = contribution_mean
        if contribution_mean is not None and field_mean not in (None, 0):
            stats[contribution_share_names[contribution_name]] = float(contribution_mean / field_mean)

    all_alpha = torch.cat(alpha_tensors, dim=0) if len(alpha_tensors) > 0 else None
    a_min, a_max, a_mean, _ = safe_stats(all_alpha)
    stats['attention_alpha_min'] = a_min
    stats['attention_alpha_max'] = a_max
    stats['attention_alpha_mean'] = a_mean
    if a_max is not None and a_max > 0.98:
        print('[Risk Warning] attention_alpha_max > 0.98; consider reducing risk_attention_bias_max or increasing risk_warmup_epochs.')

    all_bias = torch.cat(risk_bias_tensors, dim=0) if len(risk_bias_tensors) > 0 else None
    b_min, b_max, b_mean, _ = safe_stats(all_bias)
    stats['risk_bias_min'] = b_min
    stats['risk_bias_max'] = b_max
    stats['risk_bias_mean'] = b_mean
    if b_max is not None and b_max >= float(hyperparams.get('risk_attention_bias_max', 2.0)):
        print('[Risk Warning] risk bias reached clamp maximum.')

    all_legacy_bias = torch.cat(legacy_bias_tensors, dim=0) if len(legacy_bias_tensors) > 0 else None
    _, legacy_bias_max, legacy_bias_mean, _ = safe_stats(all_legacy_bias)
    stats['legacy_bias_mean'] = legacy_bias_mean
    stats['legacy_bias_max'] = legacy_bias_max

    all_gated_bias = torch.cat(gated_bias_tensors, dim=0) if len(gated_bias_tensors) > 0 else None
    _, gated_bias_max, gated_bias_mean, _ = safe_stats(all_gated_bias)
    stats['gated_bias_mean'] = gated_bias_mean
    stats['gated_bias_max'] = gated_bias_max
    stats['residual_gated_bias_mean'] = gated_bias_mean
    stats['residual_gated_bias_max'] = gated_bias_max

    all_risk_gate = torch.cat(risk_gate_tensors, dim=0) if len(risk_gate_tensors) > 0 else None
    gate_min, gate_max, gate_mean, gate_std = safe_stats(all_risk_gate)
    stats['risk_gate_min'] = gate_min
    stats['risk_gate_max'] = gate_max
    stats['risk_gate_mean'] = gate_mean
    stats['risk_gate_std'] = gate_std
    stats['risk_gate_p10'] = safe_quantile(all_risk_gate, 0.10)
    stats['risk_gate_p50'] = safe_quantile(all_risk_gate, 0.50)
    stats['risk_gate_p90'] = safe_quantile(all_risk_gate, 0.90)
    all_risk_gate_scale = torch.cat(risk_gate_scale_tensors, dim=0) if len(risk_gate_scale_tensors) > 0 else None
    scale_min, scale_max, scale_mean, scale_std = safe_stats(all_risk_gate_scale)
    stats['risk_gate_scale_min'] = scale_min
    stats['risk_gate_scale_max'] = scale_max
    stats['risk_gate_scale_mean'] = scale_mean
    stats['risk_gate_scale_std'] = scale_std
    stats['risk_gate_scale_p10'] = safe_quantile(all_risk_gate_scale, 0.10)
    stats['risk_gate_scale_p50'] = safe_quantile(all_risk_gate_scale, 0.50)
    stats['risk_gate_scale_p90'] = safe_quantile(all_risk_gate_scale, 0.90)
    all_risk_gate_delta = torch.cat(risk_gate_delta_tensors, dim=0) if len(risk_gate_delta_tensors) > 0 else None
    delta_min, delta_max, delta_mean, delta_std = safe_stats(all_risk_gate_delta)
    stats['risk_gate_delta_min'] = delta_min
    stats['risk_gate_delta_max'] = delta_max
    stats['risk_gate_delta_mean'] = delta_mean
    stats['risk_gate_delta_std'] = delta_std
    all_gate_features = torch.cat(risk_gate_feature_tensors, dim=0) if len(risk_gate_feature_tensors) > 0 else None
    if all_risk_gate is not None and all_gate_features is not None and all_gate_features.shape[0] == all_risk_gate.numel():
        stats['risk_gate_source_risk_corr'] = safe_corr(all_risk_gate, all_gate_features[:, 0])
        if all_gate_features.shape[1] > 1:
            stats['risk_gate_semantic_risk_corr'] = safe_corr(all_risk_gate, all_gate_features[:, 1])
        if all_gate_features.shape[1] > 2:
            stats['risk_gate_dynamic_risk_corr'] = safe_corr(all_risk_gate, all_gate_features[:, 2])
        if all_gate_features.shape[1] > 3:
            stats['risk_gate_proximity_risk_corr'] = safe_corr(all_risk_gate, all_gate_features[:, 3])
    if gate_feature_dims:
        stats['risk_gate_feature_dim'] = int(max(gate_feature_dims))
    if gate_feature_fallback_values:
        stats['risk_gate_feature_fallback_used'] = bool(any(gate_feature_fallback_values))
    if gate_min is not None and gate_max is not None:
        if abs(gate_max - gate_min) < 1e-8:
            print('[Risk Gate Warning] risk gate values are effectively constant.')
        if gate_max <= 1e-6 or gate_min >= 1.0 - 1e-6:
            print('[Risk Gate Warning] risk gate appears collapsed near 0 or 1.')

    if len(gamma_values) > 0:
        stats['gamma'] = float(np.mean(gamma_values))
    if len(beta_eff_values) > 0:
        stats['risk_attention_beta_eff'] = float(np.mean(beta_eff_values))

    all_edge_risk = torch.cat(edge_risk_tensors, dim=0) if len(edge_risk_tensors) > 0 else None
    _, edge_max, edge_mean, _ = safe_stats(all_edge_risk)
    stats['edge_risk_mean'] = edge_mean
    stats['edge_risk_max'] = edge_max

    all_source_risk = torch.cat(source_risk_tensors, dim=0) if len(source_risk_tensors) > 0 else None
    if all_source_risk is not None and all_alpha is not None and all_source_risk.numel() == all_alpha.numel() and all_alpha.numel() > 1:
        source_std = torch.std(all_source_risk.float(), unbiased=False)
        alpha_std = torch.std(all_alpha.float(), unbiased=False)
        if source_std > 0 and alpha_std > 0:
            corr = torch.corrcoef(torch.stack((all_source_risk.float(), all_alpha.float())))[0, 1]
            stats['attention_risk_correlation'] = float(corr.item())

    if len(semantic_fallback_values) > 0:
        stats['semantic_risk_fallback_ratio'] = float(np.mean(semantic_fallback_values))
    elif len(polygon_fallback_values) > 0:
        stats['semantic_risk_fallback_ratio'] = float(np.mean(polygon_fallback_values))
    else:
        stats['semantic_risk_fallback_ratio'] = 1.0 if stats['semantic_risk_enabled'] else 0.0
    if semantic_rule_sources:
        stats['semantic_rule_source'] = '|'.join(sorted(set(semantic_rule_sources)))
    if semantic_all_zero_reasons:
        stats['semantic_score_all_zero_reason'] = '|'.join(sorted(set(semantic_all_zero_reasons)))
    for extra_field, value in extra_count_fields.items():
        stats[extra_field] = int(value)
    for scalar_field, values in scalar_debug_values.items():
        if values:
            if scalar_field.endswith('_max'):
                stats[scalar_field] = float(np.max(values))
            else:
                stats[scalar_field] = float(np.mean(values))
    stats['polygon_semantic_fallback_ratio'] = (
        float(np.mean(polygon_fallback_values)) if polygon_fallback_values else None
    )
    stats['polygon_vehicle_outside_ratio'] = (
        float(np.mean(polygon_ratio_values)) if polygon_ratio_values else None
    )
    print('[Risk Debug] min={risk_score_min}, max={risk_score_max}, mean={risk_score_mean}, '
          'std={risk_score_std}, high_ratio={high_risk_ratio}'.format(**stats))
    return stats


def write_epoch_log(csv_path, row):
    pathlib.Path(os.path.dirname(csv_path)).mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    file_exists = os.path.exists(csv_path)
    if file_exists:
        with open(csv_path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            old_fieldnames = reader.fieldnames or []
            old_rows = list(reader)
        if old_fieldnames and old_fieldnames != fieldnames:
            merged_fieldnames = list(old_fieldnames)
            for key in fieldnames:
                if key not in merged_fieldnames:
                    merged_fieldnames.append(key)
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=merged_fieldnames)
                writer.writeheader()
                for old_row in old_rows:
                    writer.writerow({key: old_row.get(key, 'NA') for key in merged_fieldnames})
            fieldnames = merged_fieldnames
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({key: csv_value(value) for key, value in row.items()})


def save_json(path, payload):
    pathlib.Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


RISK_SCORE_CSV_FIELDS = [
    'experiment_name',
    'source',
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


def _tensor_value_at(value, index):
    if isinstance(value, torch.Tensor) and value.numel() > index:
        flat = value.detach().cpu().reshape(-1)
        item = flat[index]
        return float(item.item()) if torch.isfinite(item) else None
    return None


def collect_batch_risk_rows(trajectron,
                            experiment_name,
                            epoch,
                            split,
                            batch_index,
                            node_type,
                            source='eval'):
    model = trajectron.node_models_dict.get(node_type, None)
    if model is None:
        return []
    risk_scores = getattr(model, 'risk_scores', None)
    if not isinstance(risk_scores, torch.Tensor):
        return []

    risk_scores = torch.nan_to_num(risk_scores.detach().cpu().reshape(-1),
                                   nan=0.0,
                                   posinf=1.0,
                                   neginf=0.0)
    aqm_debug = getattr(model, 'last_aqm_debug', None) or {}
    semantic_fallback = aqm_debug.get('semantic_risk_fallback_ratio', None)
    rows = []
    for idx in range(risk_scores.numel()):
        rows.append({
            'experiment_name': experiment_name,
            'source': source,
            'epoch': epoch,
            'split': split,
            'batch_index': batch_index,
            'scene_id': None,
            'node_id': None,
            'timestep': None,
            'node_type': str(node_type),
            'risk_score': float(risk_scores[idx].item()),
            'semantic_score': _tensor_value_at(aqm_debug.get('semantic_score', None), idx),
            'dynamic_score': _tensor_value_at(aqm_debug.get('dynamic_score', None), idx),
            'proximity_score': _tensor_value_at(aqm_debug.get('proximity_score', None), idx),
            'semantic_risk_normalized': _tensor_value_at(aqm_debug.get('semantic_risk_normalized', None), idx),
            'dynamic_risk_normalized': _tensor_value_at(aqm_debug.get('dynamic_risk_normalized', None), idx),
            'proximity_risk_normalized': _tensor_value_at(aqm_debug.get('proximity_risk_normalized', None), idx),
            'weighted_semantic_contribution': _tensor_value_at(aqm_debug.get('weighted_semantic_contribution', None), idx),
            'weighted_dynamic_contribution': _tensor_value_at(aqm_debug.get('weighted_dynamic_contribution', None), idx),
            'weighted_proximity_contribution': _tensor_value_at(aqm_debug.get('weighted_proximity_contribution', None), idx),
            'semantic_risk_fallback_ratio': semantic_fallback,
        })
    return rows


def write_risk_score_exports(results_dir, experiment_name, rows, source='eval'):
    if len(rows) == 0:
        return None, None
    pathlib.Path(results_dir).mkdir(parents=True, exist_ok=True)
    suffix = 'eval' if source == 'eval' else source
    pt_path = os.path.join(results_dir, f'risk_scores_{suffix}.pt')
    csv_path = os.path.join(results_dir, f'risk_scores_{suffix}.csv')
    torch.save(rows, pt_path)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=RISK_SCORE_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in RISK_SCORE_CSV_FIELDS})
    print(f'[Risk Debug] Exported {len(rows)} per-agent risk rows to {csv_path}')
    return pt_path, csv_path


def export_attention_debug(trajectron, output_dir, epoch):
    exported = 0
    for node_type, model in trajectron.node_models_dict.items():
        last_risk_debug = getattr(model, 'last_risk_debug', None) or {}
        for edge_type, debug in last_risk_debug.items():
            if not debug:
                continue
            payload = {
                'epoch': epoch,
                'node_type': str(node_type),
                'edge_type': str(edge_type),
                'attention_weights': [value.detach().cpu() for value in debug.get('attention_weights', [])],
                'source_risk_score': [value.detach().cpu() for value in debug.get('source_risk_score', [])],
                'risk_bias': [value.detach().cpu() for value in debug.get('risk_bias', [])],
                'base_logits': [value.detach().cpu() for value in debug.get('base_logits', [])],
                'field_bias': [value.detach().cpu() for value in debug.get('field_bias', [])],
                'legacy_bias': [value.detach().cpu() for value in debug.get('legacy_bias', [])],
                'gated_bias': [value.detach().cpu() for value in debug.get('gated_bias', [])],
                'risk_gate': [value.detach().cpu() for value in debug.get('risk_gate', [])],
                'risk_gate_scale': [value.detach().cpu() for value in debug.get('risk_gate_scale', [])],
                'risk_gate_delta': [value.detach().cpu() for value in debug.get('risk_gate_delta', [])],
            'risk_gate_features': [value.detach().cpu() for value in debug.get('risk_gate_features', [])],
            'total_added_bias': [value.detach().cpu() for value in debug.get('total_added_bias', [])],
            'risk_factor': [value.detach().cpu() for value in debug.get('risk_factor', [])],
            'edge_risk': [value.detach().cpu() for value in debug.get('edge_risk', [])],
            'batch_index': list(debug.get('batch_index', [])),
            'gamma': debug.get('gamma', None),
            'risk_attention_beta_eff': debug.get('risk_attention_beta_eff', None),
            'risk_fusion_mode': debug.get('risk_fusion_mode', None),
            'risk_factor_max': debug.get('risk_factor_max', None),
            'use_risk_field': debug.get('use_risk_field', None),
                'legacy_bias_applied': debug.get('legacy_bias_applied', None),
                'use_learnable_risk_gate': debug.get('use_learnable_risk_gate', None),
                'risk_gate_type': debug.get('risk_gate_type', None),
                'risk_gate_feature_dim': debug.get('risk_gate_feature_dim', None),
                'risk_gate_feature_fallback_used': debug.get('risk_gate_feature_fallback_used', None),
            }
            safe_edge_type = re.sub(r'[<>:"/\\|?*\s]+', '_', str(edge_type)).strip('_')
            safe_node_type = re.sub(r'[<>:"/\\|?*\s]+', '_', str(node_type)).strip('_')
            path = os.path.join(output_dir, f'epoch_{epoch}_{safe_node_type}_{safe_edge_type}.pt')
            pathlib.Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
            exported += 1
    return exported


def configure_trainable_parameters(model_registrar, hyperparams, results_dir=None):
    train_gate_only = bool(hyperparams.get('train_gate_only', False))
    freeze_backbone = bool(hyperparams.get('freeze_backbone', False))
    freeze_attention_except_gate = bool(hyperparams.get('freeze_attention_except_gate', False))

    if not (train_gate_only or freeze_backbone or freeze_attention_except_gate):
        summary = {
            'mode': 'all_trainable',
            'train_gate_only': train_gate_only,
            'freeze_backbone': freeze_backbone,
            'freeze_attention_except_gate': freeze_attention_except_gate,
            'trainable_parameter_count': int(sum(p.numel() for p in model_registrar.parameters() if p.requires_grad)),
            'frozen_parameter_count': 0,
            'trainable_parameter_names': [name for name, p in model_registrar.named_parameters() if p.requires_grad],
        }
        if results_dir is not None:
            save_json(os.path.join(results_dir, 'trainable_parameters.json'), summary)
        return summary

    for _, param in model_registrar.named_parameters():
        param.requires_grad = False

    mode = 'frozen_backbone'
    for name, param in model_registrar.named_parameters():
        is_gate = 'risk_gate' in name
        is_risk_attention = 'risk_attention' in name
        if train_gate_only:
            param.requires_grad = is_gate
            mode = 'gate_only'
        elif freeze_backbone:
            if freeze_attention_except_gate:
                param.requires_grad = is_gate
                mode = 'gate_only_from_attention_freeze'
            else:
                param.requires_grad = is_risk_attention
                mode = 'risk_attention_only'

    trainable_names = [name for name, p in model_registrar.named_parameters() if p.requires_grad]
    frozen_names = [name for name, p in model_registrar.named_parameters() if not p.requires_grad]
    summary = {
        'mode': mode,
        'train_gate_only': train_gate_only,
        'freeze_backbone': freeze_backbone,
        'freeze_attention_except_gate': freeze_attention_except_gate,
        'trainable_parameter_count': int(sum(p.numel() for p in model_registrar.parameters() if p.requires_grad)),
        'frozen_parameter_count': int(sum(p.numel() for p in model_registrar.parameters() if not p.requires_grad)),
        'trainable_tensor_count': len(trainable_names),
        'frozen_tensor_count': len(frozen_names),
        'trainable_parameter_names': trainable_names,
        'frozen_parameter_names_sample': frozen_names[:100],
    }
    print('[Freeze] Trainable parameter mode: %s' % mode)
    print('[Freeze] Trainable tensors: %d, parameters: %d' %
          (summary['trainable_tensor_count'], summary['trainable_parameter_count']))
    for name in trainable_names[:80]:
        print('[Freeze] trainable: ' + name)
    if len(trainable_names) > 80:
        print('[Freeze] ... %d more trainable tensors' % (len(trainable_names) - 80))
    if summary['trainable_parameter_count'] == 0:
        raise RuntimeError('No trainable parameters remain after applying freeze configuration.')
    if results_dir is not None:
        save_json(os.path.join(results_dir, 'trainable_parameters.json'), summary)
    return summary


class NullSummaryWriter(object):
    def add_scalar(self, *args, **kwargs):
        pass

    def add_image(self, *args, **kwargs):
        pass

    def add_images(self, *args, **kwargs):
        pass

    def add_histogram(self, *args, **kwargs):
        pass

    def add_figure(self, *args, **kwargs):
        pass

# Set device for training
if not torch.cuda.is_available() or args.device == 'cpu':
    args.device = torch.device('cpu')
else:
    if torch.cuda.device_count() == 1:
        # If you have CUDA_VISIBLE_DEVICES set, which you should,
        # then this will prevent leftover flag arguments from
        # messing with the device allocation.
        args.device = 'cuda:0'

    args.device = torch.device(args.device)

if args.eval_device is None:
    args.eval_device = torch.device('cpu')
elif isinstance(args.eval_device, str):
    args.eval_device = torch.device(args.eval_device if torch.cuda.is_available() or args.eval_device == 'cpu' else 'cpu')

# This is needed for memory pinning using a DataLoader (otherwise memory is pinned to cuda:0 by default)
# Only set CUDA device if we're actually using CUDA
if args.device.type == 'cuda':
    torch.cuda.set_device(args.device)

if args.seed is not None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)


def main():
    # Load hyperparameters from json
    config_path = choose_config_path()
    if not os.path.exists(config_path):
        raise FileNotFoundError(f'Config json not found: {config_path}')
    hyperparams = load_hyperparams(config_path)

    args.train_epochs = (args.epochs
                         if args.epochs is not None
                         else hyperparams.get('train_epochs', hyperparams.get('epochs', args.train_epochs if args.train_epochs is not None else 1)))
    args.batch_size = args.batch_size if args.batch_size is not None else hyperparams.get('batch_size', 256)
    args.eval_batch_size = args.eval_batch_size if args.eval_batch_size is not None else hyperparams.get('eval_batch_size', args.batch_size)
    args.k_eval = args.k_eval if args.k_eval is not None else hyperparams.get('k_eval', 25)
    args.eval_every = get_period(args.eval_every, hyperparams.get('eval_every', 1))
    args.vis_every = get_period(args.vis_every, hyperparams.get('vis_every', 1))
    args.save_every = get_period(args.save_every, hyperparams.get('save_every', 1))
    args.data_dir = resolve_repo_path(args.data_dir if args.data_dir is not None
                                      else hyperparams.get('data_dir', 'experiments/processed'))
    args.train_data_dict = args.train_data_dict if args.train_data_dict is not None else hyperparams.get('train_data_dict', 'train.pkl')
    args.eval_data_dict = args.eval_data_dict if args.eval_data_dict is not None else hyperparams.get('eval_data_dict', 'val.pkl')
    args.log_dir = resolve_repo_path(args.log_dir if args.log_dir is not None
                                     else hyperparams.get('log_dir', 'logs'))
    args.checkpoint_dir = resolve_repo_path(args.checkpoint_dir if args.checkpoint_dir is not None
                                           else hyperparams.get('checkpoint_dir', 'checkpoints'))
    args.results_dir = resolve_repo_path(args.results_dir if args.results_dir is not None
                                        else hyperparams.get('results_dir', 'results'))
    args.load_checkpoint = (args.load_checkpoint if args.load_checkpoint is not None
                            else hyperparams.get('load_checkpoint', None))
    experiment_name = hyperparams.get('experiment_name', 'trajectronpp_experiment')
    args.incl_robot_node = (hyperparams.get('incl_robot_node', False)
                            if args.incl_robot_node is None else args.incl_robot_node)
    args.node_freq_mult_train = (hyperparams.get('node_freq_mult_train', False)
                                 if args.node_freq_mult_train is None else args.node_freq_mult_train)
    args.node_freq_mult_eval = (hyperparams.get('node_freq_mult_eval', False)
                                if args.node_freq_mult_eval is None else args.node_freq_mult_eval)
    args.scene_freq_mult_train = (hyperparams.get('scene_freq_mult_train', False)
                                  if args.scene_freq_mult_train is None else args.scene_freq_mult_train)
    args.scene_freq_mult_eval = (hyperparams.get('scene_freq_mult_eval', False)
                                 if args.scene_freq_mult_eval is None else args.scene_freq_mult_eval)
    args.scene_freq_mult_viz = (hyperparams.get('scene_freq_mult_viz', False)
                                if args.scene_freq_mult_viz is None else args.scene_freq_mult_viz)
    args.map_encoding = (hyperparams.get('use_map_encoding', False)
                         if args.map_encoding is None else args.map_encoding)
    args.augment = hyperparams.get('augment', False) if args.augment is None else args.augment
    edge_encoding = (hyperparams.get('edge_encoding', True)
                     if args.no_edge_encoding is None else not args.no_edge_encoding)

    # Add hyperparams from arguments
    hyperparams['experiment_name'] = experiment_name
    hyperparams['config_path'] = config_path
    hyperparams['train_epochs'] = args.train_epochs
    hyperparams['dynamic_edges'] = args.dynamic_edges
    hyperparams['edge_state_combine_method'] = args.edge_state_combine_method
    hyperparams['edge_influence_combine_method'] = args.edge_influence_combine_method
    hyperparams['edge_addition_filter'] = args.edge_addition_filter
    hyperparams['edge_removal_filter'] = args.edge_removal_filter
    hyperparams['batch_size'] = args.batch_size
    hyperparams['eval_batch_size'] = args.eval_batch_size
    hyperparams['k_eval'] = args.k_eval
    hyperparams['eval_every'] = args.eval_every
    hyperparams['vis_every'] = args.vis_every
    hyperparams['save_every'] = args.save_every
    hyperparams['data_dir'] = args.data_dir
    hyperparams['train_data_dict'] = args.train_data_dict
    hyperparams['eval_data_dict'] = args.eval_data_dict
    hyperparams['log_dir'] = args.log_dir
    hyperparams['checkpoint_dir'] = args.checkpoint_dir
    hyperparams['results_dir'] = args.results_dir
    hyperparams['load_checkpoint'] = args.load_checkpoint
    hyperparams['offline_scene_graph'] = args.offline_scene_graph
    hyperparams['incl_robot_node'] = args.incl_robot_node
    hyperparams['node_freq_mult_train'] = args.node_freq_mult_train
    hyperparams['node_freq_mult_eval'] = args.node_freq_mult_eval
    hyperparams['scene_freq_mult_train'] = args.scene_freq_mult_train
    hyperparams['scene_freq_mult_eval'] = args.scene_freq_mult_eval
    hyperparams['scene_freq_mult_viz'] = args.scene_freq_mult_viz
    hyperparams['edge_encoding'] = edge_encoding
    hyperparams['use_map_encoding'] = args.map_encoding
    hyperparams['augment'] = args.augment
    hyperparams['override_attention_radius'] = args.override_attention_radius

    print('-----------------------')
    print('| TRAINING PARAMETERS |')
    print('-----------------------')
    print('| experiment_name: %s' % experiment_name)
    print('| config: %s' % config_path)
    print('| batch_size: %d' % args.batch_size)
    print('| eval_batch_size: %d' % args.eval_batch_size)
    print('| device: %s' % args.device)
    print('| eval_device: %s' % args.eval_device)
    print('| train_epochs: %s' % args.train_epochs)
    print('| max_train_batches: %s' % args.max_train_batches)
    print('| max_val_batches: %s' % args.max_val_batches)
    print('| data_dir: %s' % args.data_dir)
    print('| train_data_dict: %s' % args.train_data_dict)
    print('| eval_data_dict: %s' % args.eval_data_dict)
    print('| load_checkpoint: %s' % args.load_checkpoint)
    print('| Offline Scene Graph Calculation: %s' % args.offline_scene_graph)
    print('| EE state_combine_method: %s' % args.edge_state_combine_method)
    print('| EIE scheme: %s' % args.edge_influence_combine_method)
    print('| dynamic_edges: %s' % args.dynamic_edges)
    print('| robot node: %s' % args.incl_robot_node)
    print('| edge_addition_filter: %s' % args.edge_addition_filter)
    print('| edge_removal_filter: %s' % args.edge_removal_filter)
    print('| MHL: %s' % hyperparams['minimum_history_length'])
    print('| PH: %s' % hyperparams['prediction_horizon'])
    if hyperparams.get('use_risk_module', False):
        print('| semantic_rule_source: %s' % hyperparams.get('semantic_rule_source', None))
        print('| semantic weights: risk_lane_aux_weight=%s, ped_vehicle_area_weight=%s, '
              'ped_invalid_buffered_weight=%s, ped_unknown_weight=%s' % (
                  hyperparams.get('risk_lane_aux_weight', 0.05),
                  hyperparams.get('ped_vehicle_area_weight', 1.0),
                  hyperparams.get('ped_invalid_buffered_weight', 0.7),
                  hyperparams.get('ped_unknown_weight', 0.3)))
    print('-----------------------')

    log_writer = None
    model_dir = None
    results_dir = os.path.join(args.results_dir, experiment_name)
    epoch_log_path = os.path.join(results_dir, 'train_log.csv')
    best_checkpoint_path = os.path.join(args.checkpoint_dir, f'{experiment_name}_best.pt')
    last_checkpoint_path = os.path.join(args.checkpoint_dir, f'{experiment_name}_last.pt')
    if not args.debug:
        # Create the log and model directiory if they're not present.
        model_dir = os.path.join(args.log_dir,
                                 experiment_name + '_' + time.strftime('%d_%b_%Y_%H_%M_%S', time.localtime()) + args.log_tag)
        pathlib.Path(model_dir).mkdir(parents=True, exist_ok=True)
        pathlib.Path(results_dir).mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)

        # Save config to model directory
        with open(os.path.join(model_dir, 'config.json'), 'w', encoding='utf-8') as conf_json:
            json.dump(hyperparams, conf_json, indent=2, ensure_ascii=False)

        try:
            log_writer = SummaryWriter(log_dir=model_dir)
        except PermissionError as exc:
            print(f'[Logging Warning] TensorBoardX SummaryWriter failed with PermissionError: {exc}')
            print('[Logging Warning] Falling back to NullSummaryWriter; CSV/JSON logs and checkpoints will still be written.')
            log_writer = NullSummaryWriter()

    # Load training and evaluation environments and scenes
    train_scenes = []
    train_data_path = os.path.join(args.data_dir, args.train_data_dict)
    with open(train_data_path, 'rb') as f:
        # Remove encoding parameter for Python 3.11+ compatibility
        try:
            train_env = dill.load(f)
        except (TypeError, UnicodeDecodeError):
            # Fallback for older Python 3.x compatibility
            f.seek(0)
            train_env = dill.load(f, encoding='latin1')

    for attention_radius_override in args.override_attention_radius:
        node_type1, node_type2, attention_radius = attention_radius_override.split(' ')
        train_env.attention_radius[(node_type1, node_type2)] = float(attention_radius)

    if train_env.robot_type is None and hyperparams['incl_robot_node']:
        train_env.robot_type = train_env.NodeType[0]  # TODO: Make more general, allow the user to specify?
        for scene in train_env.scenes:
            scene.add_robot_from_nodes(train_env.robot_type)

    train_scenes = train_env.scenes
    train_scenes_sample_probs = train_env.scenes_freq_mult_prop if args.scene_freq_mult_train else None

    train_dataset = EnvironmentDataset(train_env,
                                       hyperparams['state'],
                                       hyperparams['pred_state'],
                                       scene_freq_mult=hyperparams['scene_freq_mult_train'],
                                       node_freq_mult=hyperparams['node_freq_mult_train'],
                                       hyperparams=hyperparams,
                                       min_history_timesteps=hyperparams['minimum_history_length'],
                                       min_future_timesteps=hyperparams['prediction_horizon'],
                                       return_robot=not args.incl_robot_node)
    train_data_loader = dict()
    for node_type_data_set in train_dataset:
        if len(node_type_data_set) == 0:
            continue

        # On Windows, multiprocessing with num_workers > 0 can cause issues
        # Use 0 workers on Windows to avoid multiprocessing problems
        num_workers = 0 if sys.platform == 'win32' else args.preprocess_workers
        
        node_type_dataloader = utils.data.DataLoader(node_type_data_set,
                                                     collate_fn=collate,
                                                     pin_memory=False if args.device.type == 'cpu' else True,
                                                     batch_size=args.batch_size,
                                                     shuffle=True,
                                                     num_workers=num_workers)
        train_data_loader[node_type_data_set.node_type] = node_type_dataloader

    print(f"Loaded training data from {train_data_path}")

    eval_scenes = []
    eval_scenes_sample_probs = None
    if args.eval_every is not None:
        eval_data_path = os.path.join(args.data_dir, args.eval_data_dict)
        with open(eval_data_path, 'rb') as f:
            # Remove encoding parameter for Python 3.11+ compatibility
            try:
                eval_env = dill.load(f)
            except (TypeError, UnicodeDecodeError):
                # Fallback for older Python 3.x compatibility
                f.seek(0)
                eval_env = dill.load(f, encoding='latin1')

        for attention_radius_override in args.override_attention_radius:
            node_type1, node_type2, attention_radius = attention_radius_override.split(' ')
            eval_env.attention_radius[(node_type1, node_type2)] = float(attention_radius)

        if eval_env.robot_type is None and hyperparams['incl_robot_node']:
            eval_env.robot_type = eval_env.NodeType[0]  # TODO: Make more general, allow the user to specify?
            for scene in eval_env.scenes:
                scene.add_robot_from_nodes(eval_env.robot_type)

        eval_scenes = eval_env.scenes
        eval_scenes_sample_probs = eval_env.scenes_freq_mult_prop if args.scene_freq_mult_eval else None

        eval_dataset = EnvironmentDataset(eval_env,
                                          hyperparams['state'],
                                          hyperparams['pred_state'],
                                          scene_freq_mult=hyperparams['scene_freq_mult_eval'],
                                          node_freq_mult=hyperparams['node_freq_mult_eval'],
                                          hyperparams=hyperparams,
                                          min_history_timesteps=hyperparams['minimum_history_length'],
                                          min_future_timesteps=hyperparams['prediction_horizon'],
                                          return_robot=not args.incl_robot_node)
        eval_data_loader = dict()
        for node_type_data_set in eval_dataset:
            if len(node_type_data_set) == 0:
                continue

            # On Windows, multiprocessing with num_workers > 0 can cause issues
            # Use 0 workers on Windows to avoid multiprocessing problems
            num_workers = 0 if sys.platform == 'win32' else args.preprocess_workers
            
            node_type_dataloader = utils.data.DataLoader(node_type_data_set,
                                                         collate_fn=collate,
                                                         pin_memory=False if args.eval_device.type == 'cpu' else True,
                                                         batch_size=args.eval_batch_size,
                                                         shuffle=True,
                                                         num_workers=num_workers)
            eval_data_loader[node_type_data_set.node_type] = node_type_dataloader

        print(f"Loaded evaluation data from {eval_data_path}")

    # Offline Calculate Scene Graph
    if hyperparams['offline_scene_graph'] == 'yes':
        print(f"Offline calculating scene graphs")
        for i, scene in enumerate(train_scenes):
            scene.calculate_scene_graph(train_env.attention_radius,
                                        hyperparams['edge_addition_filter'],
                                        hyperparams['edge_removal_filter'])
            print(f"Created Scene Graph for Training Scene {i}")

        for i, scene in enumerate(eval_scenes):
            scene.calculate_scene_graph(eval_env.attention_radius,
                                        hyperparams['edge_addition_filter'],
                                        hyperparams['edge_removal_filter'])
            print(f"Created Scene Graph for Evaluation Scene {i}")

    model_registrar = ModelRegistrar(model_dir, args.device)

    trajectron = Trajectron(model_registrar,
                            hyperparams,
                            log_writer,
                            args.device)

    trajectron.set_environment(train_env)
    trajectron.set_annealing_params()
    print('Created Training Model.')

    eval_trajectron = None
    if args.eval_every is not None or args.vis_every is not None:
        eval_trajectron = Trajectron(model_registrar,
                                     hyperparams,
                                     log_writer,
                                     args.eval_device)
        eval_trajectron.set_environment(eval_env)
        eval_trajectron.set_annealing_params()
    print('Created Evaluation Model.')

    if args.load_checkpoint is not None:
        checkpoint_path = resolve_repo_path(args.load_checkpoint)
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"--load_checkpoint was provided but the file does not exist: {checkpoint_path}\n"
                "Full DRA-Net smoke test can run from scratch; omit --load_checkpoint to do that."
            )
        load_report = model_registrar.load_models_from_path(checkpoint_path, strict=False)
        if not args.debug:
            save_json(os.path.join(results_dir, 'checkpoint_load_report.json'), {
                'checkpoint_path': checkpoint_path,
                'missing_keys': load_report['missing_keys'],
                'expected_risk_missing_keys': load_report['expected_risk_missing_keys'],
                'unexpected_keys': load_report['unexpected_keys'],
                'shape_mismatch_keys': [
                    {'key': key, 'checkpoint_shape': list(checkpoint_shape), 'current_shape': list(current_shape)}
                    for key, checkpoint_shape, current_shape in load_report['shape_mismatch_keys']
                ],
            })

    trainable_summary = configure_trainable_parameters(model_registrar, hyperparams, None if args.debug else results_dir)
    use_filtered_optimizer = bool(hyperparams.get('train_gate_only', False)
                                  or hyperparams.get('freeze_backbone', False)
                                  or hyperparams.get('freeze_attention_except_gate', False))
    filtered_trainable_params = [param for param in model_registrar.parameters() if param.requires_grad]

    optimizer = dict()
    lr_scheduler = dict()
    for node_type in train_env.NodeType:
        if node_type not in hyperparams['pred_state']:
            continue
        if use_filtered_optimizer:
            print('[Freeze] Optimizer for %s uses %d filtered trainable tensors (%d parameters).'
                  % (node_type, trainable_summary['trainable_tensor_count'], trainable_summary['trainable_parameter_count']))
            optimizer[node_type] = optim.Adam(filtered_trainable_params, lr=hyperparams['learning_rate'])
        else:
            optimizer[node_type] = optim.Adam([{'params': model_registrar.get_all_but_name_match('map_encoder').parameters()},
                                               {'params': model_registrar.get_name_match('map_encoder').parameters(), 'lr':0.0008}], lr=hyperparams['learning_rate'])
        # Set Learning Rate
        if hyperparams['learning_rate_style'] == 'const':
            lr_scheduler[node_type] = optim.lr_scheduler.ExponentialLR(optimizer[node_type], gamma=1.0)
        elif hyperparams['learning_rate_style'] == 'exp':
            lr_scheduler[node_type] = optim.lr_scheduler.ExponentialLR(optimizer[node_type],
                                                                       gamma=hyperparams['learning_decay_rate'])

    #################################
    #           TRAINING            #
    #################################
    curr_iter_node_type = {node_type: 0 for node_type in train_data_loader.keys()}
    best_metric = None
    for epoch in range(1, args.train_epochs + 1):
        model_registrar.to(args.device)
        risk_warmup_epochs = hyperparams.get('risk_warmup_epochs', 0)
        if risk_warmup_epochs and risk_warmup_epochs > 0:
            risk_warmup_ratio = min(1.0, float(epoch) / float(risk_warmup_epochs))
        else:
            risk_warmup_ratio = 1.0
        trajectron.set_risk_warmup_ratio(risk_warmup_ratio)
        if eval_trajectron is not None:
            eval_trajectron.set_risk_warmup_ratio(risk_warmup_ratio)
        train_dataset.augment = args.augment
        epoch_train_losses = []
        last_lr = None
        for node_type, data_loader in train_data_loader.items():
            curr_iter = curr_iter_node_type[node_type]
            pbar = tqdm(data_loader, ncols=80)
            for batch_idx, batch in enumerate(pbar):
                if args.max_train_batches is not None and batch_idx >= args.max_train_batches:
                    break
                trajectron.set_curr_iter(curr_iter)
                trajectron.step_annealers(node_type)
                optimizer[node_type].zero_grad()
                train_loss = trajectron.train_loss(batch, node_type)
                if not torch.isfinite(train_loss):
                    if not args.debug:
                        model_registrar.save_models_to_path(os.path.join(results_dir, 'debug_checkpoint.pt'))
                    raise RuntimeError(f'Non-finite train loss at epoch={epoch}, node_type={node_type}, batch={batch_idx}: {train_loss}')
                pbar.set_description(f"Epoch {epoch}, {node_type} L: {train_loss.item():.2f}")
                train_loss.backward()
                # Clipping gradients.
                if hyperparams['grad_clip'] is not None:
                    nn.utils.clip_grad_value_(model_registrar.parameters(), hyperparams['grad_clip'])
                optimizer[node_type].step()

                # Stepping forward the learning rate scheduler and annealers.
                lr_scheduler[node_type].step()

                if not args.debug:
                    # Use get_last_lr() instead of get_lr() for newer PyTorch versions
                    current_lr = lr_scheduler[node_type].get_last_lr()[0] if hasattr(lr_scheduler[node_type], 'get_last_lr') else lr_scheduler[node_type].get_lr()[0]
                    last_lr = current_lr
                    log_writer.add_scalar(f"{node_type}/train/learning_rate",
                                          current_lr,
                                          curr_iter)
                    log_writer.add_scalar(f"{node_type}/train/loss", train_loss, curr_iter)

                epoch_train_losses.append(float(train_loss.detach().cpu().item()))
                curr_iter += 1
            curr_iter_node_type[node_type] = curr_iter
        train_dataset.augment = False
        if args.eval_every is not None or args.vis_every is not None:
            eval_trajectron.set_curr_iter(epoch)

        train_loss_epoch = float(np.mean(epoch_train_losses)) if len(epoch_train_losses) > 0 else None
        eval_loss_epoch = None
        eval_risk_rows_epoch = []
        risk_debug_stats = collect_risk_debug(trajectron, hyperparams)
        if str(hyperparams.get('semantic_score_variant', 'raw')).lower() == 'calibrated':
            min_hit_rate = float(hyperparams.get('semantic_calibrated_min_hit_rate', 0.95))
            hit_rate = risk_debug_stats.get('calibrated_score_hit_rate', None)
            if hit_rate is None or float(hit_rate) < min_hit_rate:
                raise RuntimeError(
                    f'Calibrated semantic score hit_rate {hit_rate} is below required {min_hit_rate}. '
                    'Check semantic_calibrated_score_paths and sample-key alignment.'
                )

        #################################
        #        VISUALIZATION          #
        #################################
        if args.vis_every is not None and not args.debug and epoch % args.vis_every == 0 and epoch > 0:
            max_hl = hyperparams['maximum_history_length']
            ph = hyperparams['prediction_horizon']
            with torch.no_grad():
                # Predict random timestep to plot for train data set
                if args.scene_freq_mult_viz:
                    scene = np.random.choice(train_scenes, p=train_scenes_sample_probs)
                else:
                    scene = np.random.choice(train_scenes)
                timestep = scene.sample_timesteps(1, min_future_timesteps=ph)
                predictions = trajectron.predict(scene,
                                                 timestep,
                                                 ph,
                                                 min_future_timesteps=ph,
                                                 z_mode=True,
                                                 gmm_mode=True,
                                                 all_z_sep=False,
                                                 full_dist=False)

                # Plot predicted timestep for random scene
                fig, ax = plt.subplots(figsize=(10, 10))
                visualization.visualize_prediction(ax,
                                                   predictions,
                                                   scene.dt,
                                                   max_hl=max_hl,
                                                   ph=ph,
                                                   map=scene.map['VISUALIZATION'] if scene.map is not None else None)
                ax.set_title(f"{scene.name}-t: {timestep}")
                log_writer.add_figure('train/prediction', fig, epoch)

                model_registrar.to(args.eval_device)
                # Predict random timestep to plot for eval data set
                if args.scene_freq_mult_viz:
                    scene = np.random.choice(eval_scenes, p=eval_scenes_sample_probs)
                else:
                    scene = np.random.choice(eval_scenes)
                timestep = scene.sample_timesteps(1, min_future_timesteps=ph)
                predictions = eval_trajectron.predict(scene,
                                                      timestep,
                                                      ph,
                                                      num_samples=20,
                                                      min_future_timesteps=ph,
                                                      z_mode=False,
                                                      full_dist=False)

                # Plot predicted timestep for random scene
                fig, ax = plt.subplots(figsize=(10, 10))
                visualization.visualize_prediction(ax,
                                                   predictions,
                                                   scene.dt,
                                                   max_hl=max_hl,
                                                   ph=ph,
                                                   map=scene.map['VISUALIZATION'] if scene.map is not None else None)
                ax.set_title(f"{scene.name}-t: {timestep}")
                log_writer.add_figure('eval/prediction', fig, epoch)

                # Predict random timestep to plot for eval data set
                predictions = eval_trajectron.predict(scene,
                                                      timestep,
                                                      ph,
                                                      min_future_timesteps=ph,
                                                      z_mode=True,
                                                      gmm_mode=True,
                                                      all_z_sep=True,
                                                      full_dist=False)

                # Plot predicted timestep for random scene
                fig, ax = plt.subplots(figsize=(10, 10))
                visualization.visualize_prediction(ax,
                                                   predictions,
                                                   scene.dt,
                                                   max_hl=max_hl,
                                                   ph=ph,
                                                   map=scene.map['VISUALIZATION'] if scene.map is not None else None)
                ax.set_title(f"{scene.name}-t: {timestep}")
                log_writer.add_figure('eval/prediction_all_z', fig, epoch)

        #################################
        #           EVALUATION          #
        #################################
        if args.eval_every is not None and not args.debug and epoch % args.eval_every == 0 and epoch > 0:
            max_hl = hyperparams['maximum_history_length']
            ph = hyperparams['prediction_horizon']
            model_registrar.to(args.eval_device)
            eval_losses_epoch = []
            with torch.no_grad():
                # Calculate evaluation loss
                for node_type, data_loader in eval_data_loader.items():
                    eval_loss = []
                    print(f"Starting Evaluation @ epoch {epoch} for node type: {node_type}")
                    pbar = tqdm(data_loader, ncols=80)
                    for batch_idx, batch in enumerate(pbar):
                        if args.max_val_batches is not None and batch_idx >= args.max_val_batches:
                            break
                        eval_loss_node_type = eval_trajectron.eval_loss(batch, node_type)
                        eval_loss_scalar = tensor_scalar(eval_loss_node_type)
                        if not np.isfinite(eval_loss_scalar):
                            raise RuntimeError(f'Non-finite eval loss at epoch={epoch}, node_type={node_type}, batch={batch_idx}: {eval_loss_scalar}')
                        pbar.set_description(f"Epoch {epoch}, {node_type} L: {eval_loss_scalar:.2f}")
                        eval_loss.append({node_type: {'nll': [eval_loss_node_type]}})
                        eval_losses_epoch.append(eval_loss_scalar)
                        if hyperparams.get('use_risk_module', False):
                            eval_risk_rows_epoch.extend(
                                collect_batch_risk_rows(eval_trajectron,
                                                        experiment_name,
                                                        epoch,
                                                        'eval',
                                                        batch_idx,
                                                        node_type,
                                                        source='eval')
                            )
                        del batch

                    if len(eval_loss) > 0:
                        evaluation.log_batch_errors(eval_loss,
                                                    log_writer,
                                                    f"{node_type}/eval_loss",
                                                    epoch)

                eval_loss_epoch = float(np.mean(eval_losses_epoch)) if len(eval_losses_epoch) > 0 else None

                if args.max_val_batches is not None:
                    print('[Smoke Eval] Skipping trajectory sampling metrics because --max_val_batches is set.')
                else:
                    # Predict batch timesteps for evaluation dataset evaluation
                    eval_batch_errors = []
                    for scene in tqdm(eval_scenes, desc='Sample Evaluation', ncols=80):
                        timesteps = scene.sample_timesteps(args.eval_batch_size)

                        predictions = eval_trajectron.predict(scene,
                                                              timesteps,
                                                              ph,
                                                              num_samples=50,
                                                              min_future_timesteps=ph,
                                                              full_dist=False)

                        eval_batch_errors.append(evaluation.compute_batch_statistics(predictions,
                                                                                     scene.dt,
                                                                                     max_hl=max_hl,
                                                                                     ph=ph,
                                                                                     node_type_enum=eval_env.NodeType,
                                                                                     map=scene.map))

                    evaluation.log_batch_errors(eval_batch_errors,
                                                log_writer,
                                                'eval',
                                                epoch,
                                                bar_plot=['kde'],
                                                box_plot=['ade', 'fde'])

                    # Predict maximum likelihood batch timesteps for evaluation dataset evaluation
                    eval_batch_errors_ml = []
                    for scene in tqdm(eval_scenes, desc='MM Evaluation', ncols=80):
                        timesteps = scene.sample_timesteps(scene.timesteps)

                        predictions = eval_trajectron.predict(scene,
                                                              timesteps,
                                                              ph,
                                                              num_samples=1,
                                                              min_future_timesteps=ph,
                                                              z_mode=True,
                                                              gmm_mode=True,
                                                              full_dist=False)

                        eval_batch_errors_ml.append(evaluation.compute_batch_statistics(predictions,
                                                                                        scene.dt,
                                                                                        max_hl=max_hl,
                                                                                        ph=ph,
                                                                                        map=scene.map,
                                                                                        node_type_enum=eval_env.NodeType,
                                                                                        kde=False))

                    evaluation.log_batch_errors(eval_batch_errors_ml,
                                                log_writer,
                                                'eval/ml',
                                                epoch)

        epoch_metric = eval_loss_epoch if eval_loss_epoch is not None else train_loss_epoch
        if not args.debug:
            row = {
                'epoch': epoch,
                'learning_rate': last_lr,
                'train_loss': train_loss_epoch,
                'val_loss': eval_loss_epoch,
                'total_loss': train_loss_epoch,
                'nll_loss': eval_loss_epoch,
                'prediction_loss': train_loss_epoch,
                'kl_loss': None,
                'risk_weighted_loss': train_loss_epoch if hyperparams.get('use_risk_weighted_loss', False) else None,
            }
            row.update(risk_debug_stats)
            risk_pt_path, risk_csv_path = (None, None)
            if len(eval_risk_rows_epoch) > 0:
                risk_pt_path, risk_csv_path = write_risk_score_exports(results_dir,
                                                                       experiment_name,
                                                                       eval_risk_rows_epoch,
                                                                       source='eval')
            row['risk_scores_export_path'] = risk_csv_path
            write_epoch_log(epoch_log_path, row)
            save_json(os.path.join(results_dir, f'eval_epoch_{epoch}.json'), row)
            if hyperparams.get('use_risk_attention', False):
                exported_debug = export_attention_debug(trajectron,
                                                        os.path.join(results_dir, 'attention_debug'),
                                                        epoch)
                if exported_debug == 0:
                    print('[Risk Debug] No attention debug tensors exported for this epoch.')
            model_registrar.save_models_to_path(last_checkpoint_path)
            if epoch_metric is not None and (best_metric is None or epoch_metric < best_metric):
                best_metric = epoch_metric
                model_registrar.save_models_to_path(best_checkpoint_path)
                save_json(os.path.join(results_dir, 'best_eval.json'), row)
                print(f'[Checkpoint] Updated best checkpoint: {best_checkpoint_path}')
            print(f'[Checkpoint] Saved last checkpoint: {last_checkpoint_path}')

        if args.save_every is not None and args.debug is False and epoch % args.save_every == 0:
            model_registrar.save_models(epoch)


if __name__ == '__main__':
    main()
