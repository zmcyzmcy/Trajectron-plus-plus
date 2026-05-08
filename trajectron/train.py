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
        'attention_alpha_min': None,
        'attention_alpha_max': None,
        'attention_alpha_mean': None,
        'attention_risk_correlation': None,
        'semantic_risk_enabled': bool(hyperparams.get('use_risk_module', False)
                                      and float(hyperparams.get('risk_semantic_weight', 0.0)) > 0.0),
        'semantic_risk_fallback_ratio': None,
    }
    for field in AQM_COMPONENT_FIELDS:
        stats[field] = None if not field.endswith('_nonfinite_count') else 0

    if not hyperparams.get('use_risk_module', False):
        stats['semantic_risk_fallback_ratio'] = 0.0
        for field in AQM_COMPONENT_FIELDS:
            stats[field] = None
        return stats

    risk_tensors = []
    component_tensors = {
        'semantic_score': [],
        'dynamic_score': [],
        'proximity_score': [],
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
    gamma_values = []

    for model in trajectron.node_models_dict.values():
        risk_scores = getattr(model, 'risk_scores', None)
        if isinstance(risk_scores, torch.Tensor):
            risk_scores = torch.nan_to_num(risk_scores.detach(), nan=0.0, posinf=1.0, neginf=0.0)
            risk_tensors.append(risk_scores.cpu().reshape(-1))

        aqm_debug = getattr(model, 'last_aqm_debug', None) or {}
        for component_name in component_tensors:
            component_value = aqm_debug.get(component_name, None)
            if isinstance(component_value, torch.Tensor):
                component_tensors[component_name].append(component_value.detach().cpu().reshape(-1))
            component_nonfinite_counts[component_name] += int(aqm_debug.get(f'{component_name}_nonfinite_count', 0) or 0)
        component_nonfinite_counts['risk_score'] += int(aqm_debug.get('risk_score_nonfinite_count', 0) or 0)

        last_risk_debug = getattr(model, 'last_risk_debug', None) or {}
        for debug in last_risk_debug.values():
            if debug is None:
                continue
            alpha = flatten_debug_values(debug.get('attention_weights', []))
            source_risk = flatten_debug_values(debug.get('source_risk_score', []))
            risk_bias = flatten_debug_values(debug.get('risk_bias', []))
            if alpha is not None:
                alpha_tensors.append(alpha)
            if source_risk is not None:
                source_risk_tensors.append(source_risk)
            if risk_bias is not None:
                risk_bias_tensors.append(risk_bias)
            if debug.get('gamma') is not None:
                gamma_values.append(float(debug['gamma']))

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

    if len(gamma_values) > 0:
        stats['gamma'] = float(np.mean(gamma_values))

    all_source_risk = torch.cat(source_risk_tensors, dim=0) if len(source_risk_tensors) > 0 else None
    if all_source_risk is not None and all_alpha is not None and all_source_risk.numel() == all_alpha.numel() and all_alpha.numel() > 1:
        source_std = torch.std(all_source_risk.float(), unbiased=False)
        alpha_std = torch.std(all_alpha.float(), unbiased=False)
        if source_std > 0 and alpha_std > 0:
            corr = torch.corrcoef(torch.stack((all_source_risk.float(), all_alpha.float())))[0, 1]
            stats['attention_risk_correlation'] = float(corr.item())

    # Current semantic rule is a documented fallback in AQM. Record this explicitly.
    stats['semantic_risk_fallback_ratio'] = 1.0 if stats['semantic_risk_enabled'] else 0.0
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
                'batch_index': list(debug.get('batch_index', [])),
                'gamma': debug.get('gamma', None),
            }
            safe_edge_type = re.sub(r'[<>:"/\\|?*\s]+', '_', str(edge_type)).strip('_')
            safe_node_type = re.sub(r'[<>:"/\\|?*\s]+', '_', str(node_type)).strip('_')
            path = os.path.join(output_dir, f'epoch_{epoch}_{safe_node_type}_{safe_edge_type}.pt')
            pathlib.Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
            exported += 1
    return exported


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
    print('| Offline Scene Graph Calculation: %s' % args.offline_scene_graph)
    print('| EE state_combine_method: %s' % args.edge_state_combine_method)
    print('| EIE scheme: %s' % args.edge_influence_combine_method)
    print('| dynamic_edges: %s' % args.dynamic_edges)
    print('| robot node: %s' % args.incl_robot_node)
    print('| edge_addition_filter: %s' % args.edge_addition_filter)
    print('| edge_removal_filter: %s' % args.edge_removal_filter)
    print('| MHL: %s' % hyperparams['minimum_history_length'])
    print('| PH: %s' % hyperparams['prediction_horizon'])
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

    optimizer = dict()
    lr_scheduler = dict()
    for node_type in train_env.NodeType:
        if node_type not in hyperparams['pred_state']:
            continue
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
