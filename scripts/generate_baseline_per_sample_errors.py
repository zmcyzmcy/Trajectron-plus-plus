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
from model.model_registrar import ModelRegistrar  # noqa: E402
from model.trajectron import Trajectron  # noqa: E402
from utils import prediction_output_to_trajectories  # noqa: E402


OUTPUT_DIR = 'results/semantic_rule_calibration'
ERROR_FIELDS = ['scene_id', 'node_id', 'node_type', 'timestep', 'baseline_ADE', 'baseline_FDE']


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
        payload['base_config'] = resolve(base_config)
    return payload


def load_env(path):
    with open(path, 'rb') as f:
        try:
            return dill.load(f)
        except (TypeError, UnicodeDecodeError):
            f.seek(0)
            return dill.load(f, encoding='latin1')


def prepare_hyperparams(config_path, data_dir, data_dict):
    hyperparams = load_json(config_path)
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
    hyperparams.setdefault('edge_encoding', True)
    hyperparams.setdefault('use_map_encoding', False)
    hyperparams.setdefault('override_attention_radius', [])
    hyperparams['use_risk_module'] = False
    hyperparams['use_risk_attention'] = False
    hyperparams['use_risk_embedding'] = False
    hyperparams['use_risk_weighted_loss'] = False
    hyperparams['data_dir'] = data_dir
    hyperparams['eval_data_dict'] = data_dict
    return hyperparams


def build_model(env, hyperparams, checkpoint, device):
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
    registrar = ModelRegistrar(resolve('results/semantic_rule_calibration/_baseline_error_model'), device)
    trajectron = Trajectron(registrar, hyperparams, None, device)
    trajectron.set_environment(env)
    trajectron.set_annealing_params()
    registrar.load_models_from_path(checkpoint, strict=False)
    registrar.to(device)
    return trajectron


def compute_errors_for_env(env, trajectron, num_samples):
    ph = trajectron.hyperparams['prediction_horizon']
    max_hl = trajectron.hyperparams['maximum_history_length']
    rows = []
    with torch.no_grad():
        for scene in env.scenes:
            timesteps = np.arange(0, max(0, scene.timesteps - ph), dtype=int)
            if timesteps.size == 0:
                continue
            predictions = trajectron.predict(scene,
                                             timesteps,
                                             ph,
                                             num_samples=num_samples,
                                             min_future_timesteps=ph,
                                             full_dist=False)
            prediction_dict, _, futures_dict = prediction_output_to_trajectories(
                predictions,
                scene.dt,
                max_hl,
                ph,
                prune_ph_to_future=True,
            )
            for timestep in sorted(prediction_dict.keys()):
                for node, pred in prediction_dict[timestep].items():
                    future = futures_dict[timestep][node]
                    ade = compute_ade(pred, future)
                    fde = compute_fde(pred, future)
                    ade = np.asarray(ade, dtype=float)
                    fde = np.asarray(fde, dtype=float)
                    ade = ade[np.isfinite(ade)]
                    fde = fde[np.isfinite(fde)]
                    if ade.size == 0 or fde.size == 0:
                        continue
                    rows.append({
                        'scene_id': scene.name,
                        'node_id': node.id,
                        'node_type': str(node.type),
                        'timestep': int(timestep),
                        'baseline_ADE': float(np.mean(ade)),
                        'baseline_FDE': float(np.mean(fde)),
                    })
    return rows


def write_csv(path, rows):
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=ERROR_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/train_int_ee_me.json')
    parser.add_argument('--checkpoint', default='checkpoints/baseline_int_ee_me_best.pt')
    parser.add_argument('--data_dir', default='experiments/processed')
    parser.add_argument('--output_dir', default=OUTPUT_DIR)
    parser.add_argument('--train_data_dict', default='nuScenes_train_mini_full_semantic_polygon_ped_lane_cached.pkl')
    parser.add_argument('--val_data_dict', default='nuScenes_val_mini_full_semantic_polygon_ped_lane_cached.pkl')
    parser.add_argument('--num_samples', type=int, default=20)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    data_dir = resolve(args.data_dir)
    output_dir = resolve(args.output_dir)
    checkpoint = resolve(args.checkpoint)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    summary = {
        'label_note': 'train errors are in-sample baseline predictions; val errors are held-out baseline predictions',
        'checkpoint': checkpoint,
        'num_samples': args.num_samples,
        'splits': {},
    }
    for split, data_dict in [('train', args.train_data_dict), ('val', args.val_data_dict)]:
        env_path = os.path.join(data_dir, data_dict)
        if not os.path.exists(env_path):
            raise FileNotFoundError(f'{split} data not found: {env_path}')
        hyperparams = prepare_hyperparams(args.config, data_dir, data_dict)
        env = load_env(env_path)
        trajectron = build_model(env, hyperparams, checkpoint, device)
        rows = compute_errors_for_env(env, trajectron, args.num_samples)
        output_csv = os.path.join(output_dir, f'baseline_per_sample_errors_{split}.csv')
        write_csv(output_csv, rows)
        summary['splits'][split] = {'input_pkl': env_path, 'output_csv': output_csv, 'rows': len(rows)}
    with open(os.path.join(output_dir, 'baseline_per_sample_error_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
