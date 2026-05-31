import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import dill
import numpy as np


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
TRAJECTRON_ROOT = os.path.join(PROJECT_ROOT, 'trajectron')
if TRAJECTRON_ROOT not in sys.path:
    sys.path.insert(0, TRAJECTRON_ROOT)


CSV_FIELDS = [
    'split',
    'scene_id',
    'node_id',
    'node_type',
    'map_name',
    'timestep_start',
    'timestep_end',
    'semantic_score_polygon_cached',
    'inside_drivable_count',
    'outside_drivable_count',
    'valid_checked_count',
    'fallback_reason',
    'cache_time_index_source',
    'length_matches_node_timesteps',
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


def save_env(env, path):
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        dill.dump(env, f, protocol=dill.HIGHEST_PROTOCOL)


def patch_nuscenes_style():
    try:
        import matplotlib.style as mpl_style
        original_use = mpl_style.use

        def use_compat(style):
            if style == 'seaborn-whitegrid':
                return original_use('seaborn-v0_8-whitegrid')
            return original_use(style)

        mpl_style.use = use_compat
    except Exception:
        pass


def resolve_map_dataroot(dataroot):
    root = resolve(dataroot)
    if os.path.exists(os.path.join(root, 'maps')):
        return root
    mini_candidate = os.path.join(root, 'v1.0-mini')
    if os.path.exists(os.path.join(mini_candidate, 'maps')):
        return mini_candidate
    return root


def node_type_name(node):
    return getattr(node.type, 'name', str(node.type))


def get_map_name(scene, node):
    return getattr(scene, 'map_name', getattr(node, 'map_name', None))


def get_global_xy(node):
    try:
        return node.get(np.array([node.first_timestep, node.last_timestep]),
                        {'global_position': ['x', 'y']},
                        padding=np.nan)
    except Exception:
        return None


def finite_score(value):
    if value is None or not math.isfinite(float(value)):
        return 0.0
    return float(max(0.0, min(1.0, float(value))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_pkl', required=True)
    parser.add_argument('--output_pkl', required=True)
    parser.add_argument('--split', required=True, choices=['train', 'val', 'test'])
    parser.add_argument('--dataroot', default='experiments/nuScenes/v1.0-mini')
    parser.add_argument('--layer', default='drivable_area')
    parser.add_argument('--round_xy_digits', type=int, default=3)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--summary_json', default=None)
    parser.add_argument('--scores_csv', default=None)
    args = parser.parse_args()

    input_pkl = resolve(args.input_pkl)
    output_pkl = resolve(args.output_pkl)
    if os.path.exists(output_pkl) and not args.overwrite:
        raise FileExistsError(f'Output already exists; pass --overwrite to replace: {output_pkl}')

    output_dir = resolve('results/semantic_polygon_debug')
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    summary_json = resolve(args.summary_json) if args.summary_json else os.path.join(
        output_dir, f'polygon_precompute_summary_{args.split}.json')
    scores_csv = resolve(args.scores_csv) if args.scores_csv else os.path.join(
        output_dir, f'polygon_precompute_scores_{args.split}.csv')

    env = load_env(input_pkl)
    map_dataroot = resolve_map_dataroot(args.dataroot)
    patch_nuscenes_style()
    from nuscenes.map_expansion.map_api import NuScenesMap

    map_cache = {}
    point_cache = {}
    cache_hits = 0
    cache_misses = 0
    record_calls = 0

    rows = []
    fallback_reasons = Counter()
    scores = []
    map_names = set()
    num_nodes = 0
    num_vehicle_nodes = 0
    num_pedestrian_nodes = 0
    vehicle_checked_points = 0
    vehicle_outside_points = 0
    length_mismatch_nodes = 0

    for scene in env.scenes:
        for node in scene.nodes:
            num_nodes += 1
            ntype = node_type_name(node)
            num_vehicle_nodes += int(ntype == 'VEHICLE')
            num_pedestrian_nodes += int(ntype == 'PEDESTRIAN')
            map_name = get_map_name(scene, node)
            if map_name:
                map_names.add(str(map_name))
            valid = np.zeros((node.timesteps,), dtype=bool)
            inside = np.zeros((node.timesteps,), dtype=bool)
            outside = np.zeros((node.timesteps,), dtype=bool)
            fallback_reason = None
            checked_count = 0
            outside_count = 0

            if ntype != 'VEHICLE':
                fallback_reason = 'pedestrian_polygon_rule_not_implemented'
            elif not map_name:
                fallback_reason = 'missing_map_name'
            else:
                xy = get_global_xy(node)
                if xy is None:
                    fallback_reason = 'missing_global_xy'
                elif xy.shape[0] != node.timesteps:
                    fallback_reason = 'global_xy_length_mismatch'
                    length_mismatch_nodes += 1
                else:
                    if map_name not in map_cache:
                        map_cache[map_name] = NuScenesMap(dataroot=map_dataroot, map_name=map_name)
                    nusc_map = map_cache[map_name]
                    for idx, point in enumerate(np.asarray(xy, dtype=float)[:, :2]):
                        if not np.isfinite(point).all():
                            continue
                        key = (str(map_name),
                               round(float(point[0]), args.round_xy_digits),
                               round(float(point[1]), args.round_xy_digits),
                               args.layer)
                        if key in point_cache:
                            is_inside = point_cache[key]
                            cache_hits += 1
                        else:
                            token = nusc_map.record_on_point(float(point[0]), float(point[1]), args.layer)
                            is_inside = bool(token)
                            point_cache[key] = is_inside
                            cache_misses += 1
                            record_calls += 1
                        valid[idx] = True
                        inside[idx] = is_inside
                        outside[idx] = not is_inside
                    checked_count = int(np.sum(valid))
                    outside_count = int(np.sum(outside & valid))
                    if checked_count <= 0:
                        fallback_reason = 'no_valid_vehicle_history_points'

            score = finite_score(outside_count / checked_count) if checked_count > 0 else 0.0
            if fallback_reason:
                fallback_reasons[fallback_reason] += 1
            scores.append(score)
            vehicle_checked_points += checked_count
            vehicle_outside_points += outside_count
            length_matches = bool(valid.shape[0] == node.timesteps)
            cached = {
                'semantic_rule_source': 'polygon_drivable_area_v2_cached',
                'semantic_score': score,
                'inside_drivable_count': int(checked_count - outside_count),
                'outside_drivable_count': int(outside_count),
                'valid_checked_count': int(checked_count),
                'fallback_reason': fallback_reason,
                'map_name': map_name,
                'layer': args.layer,
                'valid': valid,
                'inside_drivable': inside,
                'outside_drivable': outside,
                'cache_time_index_source': 'node_data_index_aligned_with_scene_timestep',
                'length_matches_node_timesteps': length_matches,
            }
            setattr(node, 'semantic_polygon_cached', cached)
            rows.append({
                'split': args.split,
                'scene_id': scene.name,
                'node_id': node.id,
                'node_type': ntype,
                'map_name': map_name,
                'timestep_start': int(node.first_timestep),
                'timestep_end': int(node.last_timestep),
                'semantic_score_polygon_cached': score,
                'inside_drivable_count': int(checked_count - outside_count),
                'outside_drivable_count': int(outside_count),
                'valid_checked_count': int(checked_count),
                'fallback_reason': fallback_reason,
                'cache_time_index_source': 'node_data_index_aligned_with_scene_timestep',
                'length_matches_node_timesteps': length_matches,
            })

    scores_arr = np.asarray([s for s in scores if np.isfinite(s)], dtype=float)
    fallback_ratio = float(sum(fallback_reasons.values()) / max(num_nodes, 1))
    env.semantic_polygon_cached = True
    env.semantic_polygon_cached_source = 'polygon_drivable_area_v2_cached'
    env.semantic_polygon_cache_summary = {
        'split': args.split,
        'input_pkl': input_pkl,
        'output_pkl': output_pkl,
    }
    save_env(env, output_pkl)

    summary = {
        'split': args.split,
        'input_pkl': input_pkl,
        'output_pkl': output_pkl,
        'num_scenes': len(env.scenes),
        'num_nodes': num_nodes,
        'num_vehicle_nodes': num_vehicle_nodes,
        'num_pedestrian_nodes': num_pedestrian_nodes,
        'num_vehicle_checked_points': int(vehicle_checked_points),
        'num_vehicle_outside_points': int(vehicle_outside_points),
        'vehicle_outside_ratio': float(vehicle_outside_points / max(vehicle_checked_points, 1)),
        'semantic_score_mean': float(np.mean(scores_arr)) if scores_arr.size else None,
        'semantic_score_max': float(np.max(scores_arr)) if scores_arr.size else None,
        'semantic_score_std': float(np.std(scores_arr)) if scores_arr.size else None,
        'semantic_score_nonzero_ratio': float(np.mean(scores_arr > 0)) if scores_arr.size else None,
        'fallback_ratio': fallback_ratio,
        'fallback_reasons_count': dict(fallback_reasons),
        'record_on_point_calls': int(record_calls),
        'record_on_point_cache_hits': int(cache_hits),
        'record_on_point_cache_misses': int(cache_misses),
        'map_names': sorted(map_names),
        'cache_time_index_source': 'node_data_index_aligned_with_scene_timestep',
        'cache_length_matches_node_timesteps': int(length_mismatch_nodes) == 0,
        'num_nodes_with_length_mismatch': int(length_mismatch_nodes),
    }
    with open(summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(scores_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
