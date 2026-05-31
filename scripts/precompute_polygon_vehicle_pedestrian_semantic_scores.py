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

RULE_SOURCE = 'polygon_vehicle_pedestrian_v1_cached'
DEBUG_DIR = 'results/semantic_polygon_debug'

COUNT_FIELDS = [
    'valid_checked_count',
    'vehicle_inside_drivable_count',
    'vehicle_outside_drivable_count',
    'ped_on_walkway_count',
    'ped_on_crosswalk_count',
    'ped_on_ped_area_count',
    'ped_on_road_segment_count',
    'ped_on_lane_count',
    'ped_on_drivable_area_count',
    'ped_on_vehicle_area_count',
    'ped_invalid_count',
    'ped_unknown_area_count',
]

HISTORY_FIELDS = [
    'valid',
    'vehicle_inside_drivable',
    'vehicle_outside_drivable',
    'ped_on_walkway',
    'ped_on_crosswalk',
    'ped_on_ped_area',
    'ped_on_road_segment',
    'ped_on_lane',
    'ped_on_drivable_area',
    'ped_on_vehicle_area',
    'ped_invalid',
    'ped_unknown_area',
]

CSV_FIELDS = [
    'split',
    'scene_id',
    'node_id',
    'node_type',
    'map_name',
    'timestep_start',
    'timestep_end',
    'semantic_rule_source',
    'semantic_score',
    'semantic_score_polygon_cached',
    'vehicle_outside_count',
    'vehicle_inside_drivable_count',
    'vehicle_outside_drivable_count',
    'valid_checked_count',
    'ped_invalid_count',
    'ped_unknown_area_count',
    'ped_on_walkway_count',
    'ped_on_crosswalk_count',
    'ped_on_vehicle_area_count',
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
    if value is None:
        return 0.0
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return float(max(0.0, min(1.0, value)))


def empty_history(timesteps):
    return {key: np.zeros((timesteps,), dtype=bool) for key in HISTORY_FIELDS}


def bool_token(nusc_map, point_cache, stats, map_name, x, y, layer, round_xy_digits):
    key = (str(map_name), round(float(x), round_xy_digits), round(float(y), round_xy_digits), layer)
    if key in point_cache:
        stats['cache_hits'] += 1
        return point_cache[key]
    token = nusc_map.record_on_point(float(x), float(y), layer)
    value = bool(token)
    point_cache[key] = value
    stats['cache_misses'] += 1
    stats['record_calls'] += 1
    return value


def count_history(history):
    return {f'{key}_count': int(np.sum(value)) for key, value in history.items() if key != 'valid'}


def write_json(path, payload):
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def read_csv_rows(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def row_key(row):
    return (
        str(row.get('scene_id', '')),
        str(row.get('node_id', '')),
        str(row.get('node_type', '')),
        str(row.get('timestep_start', '')),
        str(row.get('timestep_end', '')),
    )


def normalize_reason(value):
    if value is None:
        return ''
    value = str(value)
    return '' if value in ('None', 'nan') else value


def maybe_float(value):
    try:
        if value in (None, '', 'NA'):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def compare_vehicle_consistency(old_csv, new_csv, output_json):
    old_rows = {row_key(row): row for row in read_csv_rows(old_csv) if row.get('node_type') == 'VEHICLE'}
    new_rows = {row_key(row): row for row in read_csv_rows(new_csv) if row.get('node_type') == 'VEHICLE'}
    score_mismatch = 0
    outside_mismatch = 0
    fallback_mismatch = 0
    missing_in_new = 0
    missing_in_old = 0
    examples = []

    for key, old in old_rows.items():
        new = new_rows.get(key)
        if new is None:
            missing_in_new += 1
            if len(examples) < 10:
                examples.append({'key': key, 'reason': 'missing_in_new'})
            continue
        old_score = maybe_float(old.get('semantic_score_polygon_cached'))
        new_score = maybe_float(new.get('semantic_score_polygon_cached', new.get('semantic_score')))
        if old_score is None or new_score is None or abs(old_score - new_score) > 1e-9:
            score_mismatch += 1
            if len(examples) < 10:
                examples.append({'key': key, 'reason': 'score_mismatch',
                                 'old_score': old_score, 'new_score': new_score})

        old_outside = int(float(old.get('outside_drivable_count', 0) or 0))
        new_outside = int(float(new.get('vehicle_outside_drivable_count',
                                        new.get('vehicle_outside_count', 0)) or 0))
        if old_outside != new_outside:
            outside_mismatch += 1
            if len(examples) < 10:
                examples.append({'key': key, 'reason': 'outside_mismatch',
                                 'old_outside': old_outside, 'new_outside': new_outside})

        if normalize_reason(old.get('fallback_reason')) != normalize_reason(new.get('fallback_reason')):
            fallback_mismatch += 1
            if len(examples) < 10:
                examples.append({'key': key, 'reason': 'fallback_mismatch',
                                 'old_fallback': normalize_reason(old.get('fallback_reason')),
                                 'new_fallback': normalize_reason(new.get('fallback_reason'))})

    for key in new_rows:
        if key not in old_rows:
            missing_in_old += 1
            if len(examples) < 10:
                examples.append({'key': key, 'reason': 'missing_in_old'})

    payload = {
        'old_csv': old_csv,
        'new_csv': new_csv,
        'vehicle_old_count': len(old_rows),
        'vehicle_new_count': len(new_rows),
        'vehicle_score_mismatch_count': int(score_mismatch),
        'vehicle_outside_mismatch_count': int(outside_mismatch),
        'vehicle_fallback_mismatch_count': int(fallback_mismatch),
        'vehicle_missing_in_new_count': int(missing_in_new),
        'vehicle_missing_in_old_count': int(missing_in_old),
        'vehicle_consistency_pass': (
            score_mismatch == 0
            and outside_mismatch == 0
            and fallback_mismatch == 0
            and missing_in_new == 0
            and missing_in_old == 0
        ),
        'examples': examples,
    }
    write_json(output_json, payload)
    print(json.dumps(payload, indent=2))
    return payload


def build_cache(args):
    input_pkl = resolve(args.input_pkl)
    output_pkl = resolve(args.output_pkl)
    if os.path.exists(output_pkl) and not args.overwrite:
        raise FileExistsError(f'Output already exists; pass --overwrite to replace: {output_pkl}')

    output_dir = resolve(DEBUG_DIR)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    summary_json = resolve(args.summary_json) if args.summary_json else os.path.join(
        output_dir, f'pedestrian_precompute_summary_{args.split}.json')
    scores_csv = resolve(args.scores_csv) if args.scores_csv else os.path.join(
        output_dir, f'pedestrian_precompute_scores_{args.split}.csv')

    env = load_env(input_pkl)
    map_dataroot = resolve_map_dataroot(args.dataroot)
    patch_nuscenes_style()
    from nuscenes.map_expansion.map_api import NuScenesMap

    map_cache = {}
    point_cache = {}
    query_stats = {'cache_hits': 0, 'cache_misses': 0, 'record_calls': 0}

    rows = []
    fallback_reasons = Counter()
    vehicle_fallbacks = Counter()
    pedestrian_fallbacks = Counter()
    all_scores = []
    pedestrian_scores = []
    map_names = set()
    length_mismatch_nodes = 0
    nonfinite_scores = 0

    totals = Counter()

    for scene in env.scenes:
        for node in scene.nodes:
            totals['num_nodes'] += 1
            ntype = node_type_name(node)
            totals['num_vehicle_nodes'] += int(ntype == 'VEHICLE')
            totals['num_pedestrian_nodes'] += int(ntype == 'PEDESTRIAN')
            map_name = get_map_name(scene, node)
            if map_name:
                map_names.add(str(map_name))

            history = empty_history(node.timesteps)
            fallback_reason = None
            score = 0.0

            if ntype not in ('VEHICLE', 'PEDESTRIAN'):
                fallback_reason = 'unsupported_node_type'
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
                        x, y = float(point[0]), float(point[1])
                        history['valid'][idx] = True

                        if ntype == 'VEHICLE':
                            on_drivable = bool_token(nusc_map, point_cache, query_stats, map_name, x, y,
                                                     'drivable_area', args.round_xy_digits)
                            history['vehicle_inside_drivable'][idx] = on_drivable
                            history['vehicle_outside_drivable'][idx] = not on_drivable
                        else:
                            on_walkway = bool_token(nusc_map, point_cache, query_stats, map_name, x, y,
                                                    'walkway', args.round_xy_digits)
                            on_crosswalk = bool_token(nusc_map, point_cache, query_stats, map_name, x, y,
                                                      'ped_crossing', args.round_xy_digits)
                            on_road_segment = bool_token(nusc_map, point_cache, query_stats, map_name, x, y,
                                                         'road_segment', args.round_xy_digits)
                            on_lane = bool_token(nusc_map, point_cache, query_stats, map_name, x, y,
                                                 'lane', args.round_xy_digits)
                            on_drivable = bool_token(nusc_map, point_cache, query_stats, map_name, x, y,
                                                     'drivable_area', args.round_xy_digits)
                            on_ped_area = on_walkway or on_crosswalk
                            on_vehicle_area = on_road_segment or on_lane or on_drivable
                            # Pedestrian layers have priority over vehicle-area layers in v1.
                            invalid = on_vehicle_area and not on_ped_area
                            unknown = not (on_ped_area or on_vehicle_area)

                            history['ped_on_walkway'][idx] = on_walkway
                            history['ped_on_crosswalk'][idx] = on_crosswalk
                            history['ped_on_ped_area'][idx] = on_ped_area
                            history['ped_on_road_segment'][idx] = on_road_segment
                            history['ped_on_lane'][idx] = on_lane
                            history['ped_on_drivable_area'][idx] = on_drivable
                            history['ped_on_vehicle_area'][idx] = on_vehicle_area
                            history['ped_invalid'][idx] = invalid
                            history['ped_unknown_area'][idx] = unknown

                    valid_count = int(np.sum(history['valid']))
                    if valid_count <= 0:
                        fallback_reason = (
                            'no_valid_vehicle_history_points'
                            if ntype == 'VEHICLE'
                            else 'no_valid_pedestrian_history_points'
                        )
                    elif ntype == 'VEHICLE':
                        outside_count = int(np.sum(history['vehicle_outside_drivable'] & history['valid']))
                        score = finite_score(outside_count / valid_count)
                    else:
                        invalid_count = int(np.sum(history['ped_invalid'] & history['valid']))
                        score = finite_score(invalid_count / valid_count)

            if not math.isfinite(float(score)):
                nonfinite_scores += 1
            score = finite_score(score)
            all_scores.append(score)
            if ntype == 'PEDESTRIAN':
                pedestrian_scores.append(score)

            counts = {
                'valid_checked_count': int(np.sum(history['valid'])),
                'vehicle_inside_drivable_count': int(np.sum(history['vehicle_inside_drivable'] & history['valid'])),
                'vehicle_outside_drivable_count': int(np.sum(history['vehicle_outside_drivable'] & history['valid'])),
                'ped_on_walkway_count': int(np.sum(history['ped_on_walkway'] & history['valid'])),
                'ped_on_crosswalk_count': int(np.sum(history['ped_on_crosswalk'] & history['valid'])),
                'ped_on_ped_area_count': int(np.sum(history['ped_on_ped_area'] & history['valid'])),
                'ped_on_road_segment_count': int(np.sum(history['ped_on_road_segment'] & history['valid'])),
                'ped_on_lane_count': int(np.sum(history['ped_on_lane'] & history['valid'])),
                'ped_on_drivable_area_count': int(np.sum(history['ped_on_drivable_area'] & history['valid'])),
                'ped_on_vehicle_area_count': int(np.sum(history['ped_on_vehicle_area'] & history['valid'])),
                'ped_invalid_count': int(np.sum(history['ped_invalid'] & history['valid'])),
                'ped_unknown_area_count': int(np.sum(history['ped_unknown_area'] & history['valid'])),
            }
            for key, value in counts.items():
                totals[key] += int(value)

            if fallback_reason:
                fallback_reasons[fallback_reason] += 1
                if ntype == 'VEHICLE':
                    vehicle_fallbacks[fallback_reason] += 1
                elif ntype == 'PEDESTRIAN':
                    pedestrian_fallbacks[fallback_reason] += 1

            length_matches = all(value.shape[0] == node.timesteps for value in history.values())
            cached = {
                'semantic_rule_source': RULE_SOURCE,
                'semantic_score': score,
                'node_type': ntype,
                'map_name': map_name,
                'fallback_reason': fallback_reason,
                'pedestrian_semantic_buffer_m': float(args.pedestrian_semantic_buffer_m),
                'cache_time_index_source': 'node_data_index_aligned_with_scene_timestep',
                'length_matches_node_timesteps': bool(length_matches),
            }
            cached.update(counts)
            cached.update({
                'inside_drivable_count': counts['vehicle_inside_drivable_count'],
                'outside_drivable_count': counts['vehicle_outside_drivable_count'],
            })
            history_payload = {key: value for key, value in history.items()}
            setattr(node, 'semantic_polygon_cached', cached)
            setattr(node, 'semantic_polygon_cached_history', history_payload)

            rows.append({
                'split': args.split,
                'scene_id': scene.name,
                'node_id': node.id,
                'node_type': ntype,
                'map_name': map_name,
                'timestep_start': int(node.first_timestep),
                'timestep_end': int(node.last_timestep),
                'semantic_rule_source': RULE_SOURCE,
                'semantic_score': score,
                'semantic_score_polygon_cached': score,
                'vehicle_outside_count': counts['vehicle_outside_drivable_count'],
                'vehicle_inside_drivable_count': counts['vehicle_inside_drivable_count'],
                'vehicle_outside_drivable_count': counts['vehicle_outside_drivable_count'],
                'valid_checked_count': counts['valid_checked_count'],
                'ped_invalid_count': counts['ped_invalid_count'],
                'ped_unknown_area_count': counts['ped_unknown_area_count'],
                'ped_on_walkway_count': counts['ped_on_walkway_count'],
                'ped_on_crosswalk_count': counts['ped_on_crosswalk_count'],
                'ped_on_vehicle_area_count': counts['ped_on_vehicle_area_count'],
                'fallback_reason': fallback_reason,
                'cache_time_index_source': 'node_data_index_aligned_with_scene_timestep',
                'length_matches_node_timesteps': bool(length_matches),
            })

    scores_arr = np.asarray([s for s in all_scores if np.isfinite(s)], dtype=float)
    ped_scores_arr = np.asarray([s for s in pedestrian_scores if np.isfinite(s)], dtype=float)
    num_nodes = int(totals['num_nodes'])
    num_vehicle = int(totals['num_vehicle_nodes'])
    num_ped = int(totals['num_pedestrian_nodes'])
    vehicle_checked = int(totals['vehicle_inside_drivable_count'] + totals['vehicle_outside_drivable_count'])
    vehicle_outside = int(totals['vehicle_outside_drivable_count'])
    pedestrian_checked = int(sum(row['valid_checked_count'] for row in rows if row['node_type'] == 'PEDESTRIAN'))
    pedestrian_invalid = int(totals['ped_invalid_count'])
    pedestrian_unknown = int(totals['ped_unknown_area_count'])

    too_sparse = bool((ped_scores_arr.size > 0) and (float(np.mean(ped_scores_arr > 0)) < 0.01))
    too_aggressive = bool((ped_scores_arr.size > 0) and (float(np.mean(ped_scores_arr)) > 0.5))

    env.semantic_polygon_cached = True
    env.semantic_polygon_cached_source = RULE_SOURCE
    env.semantic_polygon_cache_summary = {
        'split': args.split,
        'input_pkl': input_pkl,
        'output_pkl': output_pkl,
        'semantic_rule_source': RULE_SOURCE,
        'pedestrian_semantic_buffer_m': float(args.pedestrian_semantic_buffer_m),
    }
    save_env(env, output_pkl)

    summary = {
        'split': args.split,
        'input_pkl': input_pkl,
        'output_pkl': output_pkl,
        'semantic_rule_source': RULE_SOURCE,
        'pedestrian_layer_priority': 'ped_crossing/walkway override road_segment/lane/drivable_area',
        'pedestrian_semantic_buffer_m': float(args.pedestrian_semantic_buffer_m),
        'num_scenes': len(env.scenes),
        'num_nodes': num_nodes,
        'num_vehicle_nodes': num_vehicle,
        'num_pedestrian_nodes': num_ped,
        'vehicle_checked_points': vehicle_checked,
        'vehicle_outside_points': vehicle_outside,
        'vehicle_outside_ratio': float(vehicle_outside / max(vehicle_checked, 1)),
        'pedestrian_checked_points': pedestrian_checked,
        'pedestrian_invalid_points': pedestrian_invalid,
        'pedestrian_invalid_ratio': float(pedestrian_invalid / max(pedestrian_checked, 1)),
        'ped_on_walkway_points': int(totals['ped_on_walkway_count']),
        'ped_on_crosswalk_points': int(totals['ped_on_crosswalk_count']),
        'ped_on_vehicle_area_points': int(totals['ped_on_vehicle_area_count']),
        'ped_unknown_area_points': pedestrian_unknown,
        'pedestrian_unknown_area_ratio': float(pedestrian_unknown / max(pedestrian_checked, 1)),
        'semantic_score_mean': float(np.mean(scores_arr)) if scores_arr.size else None,
        'semantic_score_max': float(np.max(scores_arr)) if scores_arr.size else None,
        'semantic_score_std': float(np.std(scores_arr)) if scores_arr.size else None,
        'semantic_score_nonzero_ratio': float(np.mean(scores_arr > 0)) if scores_arr.size else None,
        'semantic_score_nonfinite_count': int(nonfinite_scores),
        'pedestrian_semantic_score_mean': float(np.mean(ped_scores_arr)) if ped_scores_arr.size else None,
        'pedestrian_semantic_score_max': float(np.max(ped_scores_arr)) if ped_scores_arr.size else None,
        'pedestrian_semantic_score_nonzero_ratio': float(np.mean(ped_scores_arr > 0)) if ped_scores_arr.size else None,
        'vehicle_fallback_ratio': float(sum(vehicle_fallbacks.values()) / max(num_vehicle, 1)),
        'pedestrian_fallback_ratio': float(sum(pedestrian_fallbacks.values()) / max(num_ped, 1)),
        'overall_fallback_ratio': float(sum(fallback_reasons.values()) / max(num_nodes, 1)),
        'fallback_ratio': float(sum(fallback_reasons.values()) / max(num_nodes, 1)),
        'fallback_reasons_count': dict(fallback_reasons),
        'vehicle_fallback_reasons_count': dict(vehicle_fallbacks),
        'pedestrian_fallback_reasons_count': dict(pedestrian_fallbacks),
        'record_on_point_calls': int(query_stats['record_calls']),
        'record_on_point_cache_hits': int(query_stats['cache_hits']),
        'record_on_point_cache_misses': int(query_stats['cache_misses']),
        'map_names': sorted(map_names),
        'cache_time_index_source': 'node_data_index_aligned_with_scene_timestep',
        'cache_length_matches_node_timesteps': int(length_mismatch_nodes) == 0,
        'num_nodes_with_length_mismatch': int(length_mismatch_nodes),
        'too_sparse': too_sparse,
        'too_aggressive': too_aggressive,
        'should_train_20epoch': bool(not too_sparse and not too_aggressive),
    }
    write_json(summary_json, summary)
    with open(scores_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_pkl')
    parser.add_argument('--output_pkl')
    parser.add_argument('--split', choices=['train', 'val', 'test'])
    parser.add_argument('--dataroot', default='experiments/nuScenes/v1.0-mini')
    parser.add_argument('--round_xy_digits', type=int, default=3)
    parser.add_argument('--pedestrian_semantic_buffer_m', type=float, default=0.0)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--summary_json', default=None)
    parser.add_argument('--scores_csv', default=None)
    parser.add_argument('--compare_vehicle_consistency', action='store_true')
    parser.add_argument('--old_vehicle_csv', default='results/semantic_polygon_debug/polygon_precompute_scores_val.csv')
    parser.add_argument('--new_vehicle_csv', default='results/semantic_polygon_debug/pedestrian_precompute_scores_val.csv')
    parser.add_argument('--consistency_json',
                        default='results/semantic_polygon_debug/pedestrian_vehicle_consistency.json')
    args = parser.parse_args()

    if args.compare_vehicle_consistency:
        compare_vehicle_consistency(resolve(args.old_vehicle_csv),
                                    resolve(args.new_vehicle_csv),
                                    resolve(args.consistency_json))
        return

    missing = [name for name in ('input_pkl', 'output_pkl', 'split') if getattr(args, name) is None]
    if missing:
        raise ValueError('Missing required arguments for precompute: ' + ', '.join(missing))
    if float(args.pedestrian_semantic_buffer_m) != 0.0:
        raise ValueError('pedestrian_semantic_buffer_m is reserved for later versions and must be 0.0 in v1.')
    build_cache(args)


if __name__ == '__main__':
    main()
