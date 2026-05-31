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

RULE_SOURCE = 'polygon_vehicle_pedestrian_lane_v1_cached'
DEBUG_DIR = 'results/semantic_polygon_debug'

HISTORY_FIELDS = [
    'valid',
    'vehicle_inside_drivable',
    'vehicle_outside_drivable',
    'vehicle_on_lane',
    'vehicle_on_lane_connector',
    'vehicle_off_lane_aux',
    'vehicle_lane_aux_valid',
    'ped_on_walkway',
    'ped_on_crosswalk',
    'ped_on_ped_area',
    'ped_on_ped_area_buffered',
    'ped_near_ped_area_buffer',
    'ped_on_road_segment',
    'ped_on_lane',
    'ped_on_drivable_area',
    'ped_on_vehicle_area',
    'ped_invalid',
    'ped_invalid_buffered',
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
    'base_semantic_score',
    'lane_aux_score',
    'pedestrian_old_rule_score',
    'semantic_score_polygon_cached',
    'vehicle_outside_count',
    'vehicle_inside_drivable_count',
    'vehicle_outside_drivable_count',
    'vehicle_on_lane_count',
    'vehicle_on_lane_connector_count',
    'vehicle_off_lane_aux_count',
    'vehicle_lane_aux_valid_count',
    'valid_checked_count',
    'ped_invalid_count',
    'ped_invalid_buffered_count',
    'ped_buffer_recovered_count',
    'ped_unknown_area_count',
    'ped_on_walkway_count',
    'ped_on_crosswalk_count',
    'ped_on_ped_area_count',
    'ped_on_ped_area_buffered_count',
    'ped_near_ped_area_buffer_count',
    'ped_on_vehicle_area_count',
    'fallback_reason',
    'speed_available',
    'speed_unavailable',
    'use_lane_aux_in_score',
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


def node_get(node, timestep_range, state):
    try:
        return node.get(timestep_range, state, padding=np.nan)
    except Exception:
        return None


def get_global_xy(node):
    return node_get(node, np.array([node.first_timestep, node.last_timestep]),
                    {'global_position': ['x', 'y']})


def get_velocity_xy(node):
    return node_get(node, np.array([node.first_timestep, node.last_timestep]),
                    {'velocity': ['x', 'y']})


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
    if layer in stats['unsupported_layers']:
        stats['cache_hits'] += 1
        point_cache[key] = False
        return False
    try:
        token = nusc_map.record_on_point(float(x), float(y), layer)
        value = bool(token)
    except ValueError as exc:
        value = False
        stats['unsupported_layers'].add(layer)
        stats['layer_error_count'] += 1
        stats['layer_errors'][layer] += 1
        stats['layer_error_messages'][str(exc)] += 1
    point_cache[key] = value
    stats['cache_misses'] += 1
    stats['record_calls'] += 1
    return value


def near_ped_area_buffer(nusc_map, point_cache, stats, map_name, x, y, buffer_m, round_xy_digits):
    if buffer_m <= 0:
        return False
    offsets = [
        (buffer_m, 0.0),
        (-buffer_m, 0.0),
        (0.0, buffer_m),
        (0.0, -buffer_m),
        (buffer_m, buffer_m),
        (buffer_m, -buffer_m),
        (-buffer_m, buffer_m),
        (-buffer_m, -buffer_m),
    ]
    for dx, dy in offsets:
        ox, oy = x + dx, y + dy
        if bool_token(nusc_map, point_cache, stats, map_name, ox, oy, 'walkway', round_xy_digits):
            return True
        if bool_token(nusc_map, point_cache, stats, map_name, ox, oy, 'ped_crossing', round_xy_digits):
            return True
    return False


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


def maybe_int(value):
    try:
        if value in (None, '', 'NA'):
            return None
        return int(float(value))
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
        old_score = maybe_float(old.get('semantic_score_polygon_cached', old.get('semantic_score')))
        new_score = maybe_float(new.get('base_semantic_score'))
        if old_score is None or new_score is None or abs(old_score - new_score) > 1e-9:
            score_mismatch += 1
            if len(examples) < 10:
                examples.append({'key': key, 'reason': 'score_mismatch',
                                 'old_score': old_score, 'new_base_score': new_score})

        old_outside = maybe_int(old.get('vehicle_outside_drivable_count',
                                        old.get('vehicle_outside_count', 0))) or 0
        new_outside = maybe_int(new.get('vehicle_outside_drivable_count',
                                        new.get('vehicle_outside_count', 0))) or 0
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


def compare_pedestrian_old_rule_consistency(old_csv, new_csv, output_json):
    old_rows = {row_key(row): row for row in read_csv_rows(old_csv) if row.get('node_type') == 'PEDESTRIAN'}
    new_rows = {row_key(row): row for row in read_csv_rows(new_csv) if row.get('node_type') == 'PEDESTRIAN'}
    invalid_mismatch = 0
    score_mismatch = 0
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
        old_invalid = maybe_int(old.get('ped_invalid_count')) or 0
        new_invalid = maybe_int(new.get('ped_invalid_count')) or 0
        if old_invalid != new_invalid:
            invalid_mismatch += 1
            if len(examples) < 10:
                examples.append({'key': key, 'reason': 'invalid_count_mismatch',
                                 'old_invalid': old_invalid, 'new_invalid': new_invalid})

        old_score = maybe_float(old.get('semantic_score_polygon_cached', old.get('semantic_score')))
        new_score = maybe_float(new.get('pedestrian_old_rule_score'))
        if old_score is None or new_score is None or abs(old_score - new_score) > 1e-9:
            score_mismatch += 1
            if len(examples) < 10:
                examples.append({'key': key, 'reason': 'old_rule_score_mismatch',
                                 'old_score': old_score, 'new_old_rule_score': new_score})

    for key in new_rows:
        if key not in old_rows:
            missing_in_old += 1
            if len(examples) < 10:
                examples.append({'key': key, 'reason': 'missing_in_old'})

    payload = {
        'old_csv': old_csv,
        'new_csv': new_csv,
        'pedestrian_old_count': len(old_rows),
        'pedestrian_new_count': len(new_rows),
        'pedestrian_invalid_mismatch_count': int(invalid_mismatch),
        'pedestrian_old_rule_score_mismatch_count': int(score_mismatch),
        'pedestrian_missing_in_new_count': int(missing_in_new),
        'pedestrian_missing_in_old_count': int(missing_in_old),
        'pedestrian_old_rule_consistency_pass': (
            invalid_mismatch == 0
            and score_mismatch == 0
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
        output_dir, f'ped_lane_precompute_summary_{args.split}.json')
    scores_csv = resolve(args.scores_csv) if args.scores_csv else os.path.join(
        output_dir, f'ped_lane_precompute_scores_{args.split}.csv')

    env = load_env(input_pkl)
    map_dataroot = resolve_map_dataroot(args.dataroot)
    patch_nuscenes_style()
    from nuscenes.map_expansion.map_api import NuScenesMap

    map_cache = {}
    point_cache = {}
    query_stats = {
        'cache_hits': 0,
        'cache_misses': 0,
        'record_calls': 0,
        'layer_error_count': 0,
        'layer_errors': Counter(),
        'layer_error_messages': Counter(),
        'unsupported_layers': set(),
    }

    rows = []
    node_updates = []
    fallback_reasons = Counter()
    vehicle_fallbacks = Counter()
    pedestrian_fallbacks = Counter()
    map_names = set()
    length_mismatch_nodes = 0
    nonfinite_scores = 0
    totals = Counter()
    lane_aux_scores = []
    pedestrian_scores = []
    all_scores = []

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
            base_score = 0.0
            lane_aux_score = 0.0
            pedestrian_old_rule_score = 0.0
            semantic_score = 0.0
            speed_available = False
            speed_unavailable = False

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
                    velocities = None
                    if ntype == 'VEHICLE':
                        velocities = get_velocity_xy(node)
                        speed_available = (
                            velocities is not None
                            and getattr(velocities, 'shape', (0,))[0] == node.timesteps
                        )
                        speed_unavailable = not speed_available

                    for idx, point in enumerate(np.asarray(xy, dtype=float)[:, :2]):
                        if not np.isfinite(point).all():
                            continue
                        x, y = float(point[0]), float(point[1])
                        history['valid'][idx] = True

                        if ntype == 'VEHICLE':
                            on_drivable = bool_token(nusc_map, point_cache, query_stats, map_name, x, y,
                                                     'drivable_area', args.round_xy_digits)
                            on_lane = bool_token(nusc_map, point_cache, query_stats, map_name, x, y,
                                                 'lane', args.round_xy_digits)
                            on_lane_connector = bool_token(nusc_map, point_cache, query_stats, map_name, x, y,
                                                           'lane_connector', args.round_xy_digits)
                            lane_aux_valid = True
                            if speed_available:
                                velocity = np.asarray(velocities[idx], dtype=float)
                                if np.isfinite(velocity).all():
                                    lane_aux_valid = float(np.linalg.norm(velocity[:2])) >= float(
                                        args.vehicle_lane_aux_min_speed_mps)
                                else:
                                    lane_aux_valid = False
                            off_lane_aux = on_drivable and not (on_lane or on_lane_connector) and lane_aux_valid

                            history['vehicle_inside_drivable'][idx] = on_drivable
                            history['vehicle_outside_drivable'][idx] = not on_drivable
                            history['vehicle_on_lane'][idx] = on_lane
                            history['vehicle_on_lane_connector'][idx] = on_lane_connector
                            history['vehicle_lane_aux_valid'][idx] = lane_aux_valid
                            history['vehicle_off_lane_aux'][idx] = off_lane_aux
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
                            near_buffer = False
                            if not on_ped_area and on_vehicle_area:
                                near_buffer = near_ped_area_buffer(
                                    nusc_map, point_cache, query_stats, map_name, x, y,
                                    float(args.pedestrian_semantic_buffer_m), args.round_xy_digits)
                            on_ped_area_buffered = on_ped_area or near_buffer
                            invalid = on_vehicle_area and not on_ped_area
                            invalid_buffered = on_vehicle_area and not on_ped_area_buffered
                            unknown = not (on_ped_area or on_vehicle_area)

                            history['ped_on_walkway'][idx] = on_walkway
                            history['ped_on_crosswalk'][idx] = on_crosswalk
                            history['ped_on_ped_area'][idx] = on_ped_area
                            history['ped_near_ped_area_buffer'][idx] = near_buffer
                            history['ped_on_ped_area_buffered'][idx] = on_ped_area_buffered
                            history['ped_on_road_segment'][idx] = on_road_segment
                            history['ped_on_lane'][idx] = on_lane
                            history['ped_on_drivable_area'][idx] = on_drivable
                            history['ped_on_vehicle_area'][idx] = on_vehicle_area
                            history['ped_invalid'][idx] = invalid
                            history['ped_invalid_buffered'][idx] = invalid_buffered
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
                        lane_valid_count = int(np.sum(history['vehicle_lane_aux_valid'] & history['valid']))
                        lane_aux_count = int(np.sum(history['vehicle_off_lane_aux'] & history['valid']))
                        base_score = finite_score(outside_count / valid_count)
                        lane_aux_score = finite_score(lane_aux_count / max(lane_valid_count, 1))
                    else:
                        old_invalid_count = int(np.sum(history['ped_invalid'] & history['valid']))
                        buffered_invalid_count = int(np.sum(history['ped_invalid_buffered'] & history['valid']))
                        pedestrian_old_rule_score = finite_score(old_invalid_count / valid_count)
                        semantic_score = finite_score(buffered_invalid_count / valid_count)

            counts = {
                'valid_checked_count': int(np.sum(history['valid'])),
                'vehicle_inside_drivable_count': int(np.sum(history['vehicle_inside_drivable'] & history['valid'])),
                'vehicle_outside_drivable_count': int(np.sum(history['vehicle_outside_drivable'] & history['valid'])),
                'vehicle_on_lane_count': int(np.sum(history['vehicle_on_lane'] & history['valid'])),
                'vehicle_on_lane_connector_count': int(np.sum(history['vehicle_on_lane_connector'] & history['valid'])),
                'vehicle_off_lane_aux_count': int(np.sum(history['vehicle_off_lane_aux'] & history['valid'])),
                'vehicle_lane_aux_valid_count': int(np.sum(history['vehicle_lane_aux_valid'] & history['valid'])),
                'ped_on_walkway_count': int(np.sum(history['ped_on_walkway'] & history['valid'])),
                'ped_on_crosswalk_count': int(np.sum(history['ped_on_crosswalk'] & history['valid'])),
                'ped_on_ped_area_count': int(np.sum(history['ped_on_ped_area'] & history['valid'])),
                'ped_on_ped_area_buffered_count': int(np.sum(history['ped_on_ped_area_buffered'] & history['valid'])),
                'ped_near_ped_area_buffer_count': int(np.sum(history['ped_near_ped_area_buffer'] & history['valid'])),
                'ped_on_road_segment_count': int(np.sum(history['ped_on_road_segment'] & history['valid'])),
                'ped_on_lane_count': int(np.sum(history['ped_on_lane'] & history['valid'])),
                'ped_on_drivable_area_count': int(np.sum(history['ped_on_drivable_area'] & history['valid'])),
                'ped_on_vehicle_area_count': int(np.sum(history['ped_on_vehicle_area'] & history['valid'])),
                'ped_invalid_count': int(np.sum(history['ped_invalid'] & history['valid'])),
                'ped_invalid_buffered_count': int(np.sum(history['ped_invalid_buffered'] & history['valid'])),
                'ped_unknown_area_count': int(np.sum(history['ped_unknown_area'] & history['valid'])),
            }
            counts['ped_buffer_recovered_count'] = int(
                np.sum(history['ped_invalid'] & ~history['ped_invalid_buffered'] & history['valid']))
            for key, value in counts.items():
                totals[key] += int(value)

            if ntype == 'VEHICLE':
                lane_aux_scores.append(lane_aux_score)
            elif ntype == 'PEDESTRIAN':
                pedestrian_scores.append(semantic_score)

            if fallback_reason:
                fallback_reasons[fallback_reason] += 1
                if ntype == 'VEHICLE':
                    vehicle_fallbacks[fallback_reason] += 1
                elif ntype == 'PEDESTRIAN':
                    pedestrian_fallbacks[fallback_reason] += 1
            totals['speed_available_vehicle_nodes'] += int(ntype == 'VEHICLE' and speed_available)
            totals['speed_unavailable_count'] += int(ntype == 'VEHICLE' and speed_unavailable)

            length_matches = all(value.shape[0] == node.timesteps for value in history.values())
            cached = {
                'semantic_rule_source': RULE_SOURCE,
                'semantic_score': semantic_score,
                'base_semantic_score': base_score,
                'lane_aux_score': lane_aux_score,
                'pedestrian_old_rule_score': pedestrian_old_rule_score,
                'node_type': ntype,
                'map_name': map_name,
                'fallback_reason': fallback_reason,
                'pedestrian_semantic_buffer_m': float(args.pedestrian_semantic_buffer_m),
                'vehicle_lane_aux_min_speed_mps': float(args.vehicle_lane_aux_min_speed_mps),
                'risk_lane_aux_weight': float(args.risk_lane_aux_weight),
                'use_lane_aux_in_score': bool(args.use_lane_aux_in_score),
                'speed_available': bool(speed_available),
                'speed_unavailable': bool(speed_unavailable),
                'cache_time_index_source': 'node_data_index_aligned_with_scene_timestep',
                'length_matches_node_timesteps': bool(length_matches),
            }
            cached.update(counts)
            cached.update({
                'inside_drivable_count': counts['vehicle_inside_drivable_count'],
                'outside_drivable_count': counts['vehicle_outside_drivable_count'],
            })
            history_payload = {key: value for key, value in history.items()}
            node_updates.append((node, cached, history_payload, ntype))

            rows.append({
                'split': args.split,
                'scene_id': scene.name,
                'node_id': node.id,
                'node_type': ntype,
                'map_name': map_name,
                'timestep_start': int(node.first_timestep),
                'timestep_end': int(node.last_timestep),
                'semantic_rule_source': RULE_SOURCE,
                'semantic_score': semantic_score,
                'base_semantic_score': base_score,
                'lane_aux_score': lane_aux_score,
                'pedestrian_old_rule_score': pedestrian_old_rule_score,
                'semantic_score_polygon_cached': semantic_score,
                'vehicle_outside_count': counts['vehicle_outside_drivable_count'],
                'vehicle_inside_drivable_count': counts['vehicle_inside_drivable_count'],
                'vehicle_outside_drivable_count': counts['vehicle_outside_drivable_count'],
                'vehicle_on_lane_count': counts['vehicle_on_lane_count'],
                'vehicle_on_lane_connector_count': counts['vehicle_on_lane_connector_count'],
                'vehicle_off_lane_aux_count': counts['vehicle_off_lane_aux_count'],
                'vehicle_lane_aux_valid_count': counts['vehicle_lane_aux_valid_count'],
                'valid_checked_count': counts['valid_checked_count'],
                'ped_invalid_count': counts['ped_invalid_count'],
                'ped_invalid_buffered_count': counts['ped_invalid_buffered_count'],
                'ped_buffer_recovered_count': counts['ped_buffer_recovered_count'],
                'ped_unknown_area_count': counts['ped_unknown_area_count'],
                'ped_on_walkway_count': counts['ped_on_walkway_count'],
                'ped_on_crosswalk_count': counts['ped_on_crosswalk_count'],
                'ped_on_ped_area_count': counts['ped_on_ped_area_count'],
                'ped_on_ped_area_buffered_count': counts['ped_on_ped_area_buffered_count'],
                'ped_near_ped_area_buffer_count': counts['ped_near_ped_area_buffer_count'],
                'ped_on_vehicle_area_count': counts['ped_on_vehicle_area_count'],
                'fallback_reason': fallback_reason,
                'speed_available': bool(speed_available),
                'speed_unavailable': bool(speed_unavailable),
                'use_lane_aux_in_score': bool(args.use_lane_aux_in_score),
                'cache_time_index_source': 'node_data_index_aligned_with_scene_timestep',
                'length_matches_node_timesteps': bool(length_matches),
            })

    lane_arr = np.asarray([s for s in lane_aux_scores if np.isfinite(s)], dtype=float)
    ped_arr = np.asarray([s for s in pedestrian_scores if np.isfinite(s)], dtype=float)
    lane_aux_too_sparse = bool(lane_arr.size > 0 and float(np.mean(lane_arr > 0)) < 0.01)
    lane_aux_too_aggressive = bool(lane_arr.size > 0 and float(np.mean(lane_arr)) > 0.5)
    effective_use_lane_aux = bool(args.use_lane_aux_in_score and not lane_aux_too_aggressive)

    for idx, (node, cached, history_payload, ntype) in enumerate(node_updates):
        if ntype == 'VEHICLE':
            score = cached['base_semantic_score']
            if effective_use_lane_aux:
                score = finite_score(score + float(args.risk_lane_aux_weight) * cached['lane_aux_score'])
            cached['semantic_score'] = score
            cached['use_lane_aux_in_score'] = effective_use_lane_aux
        else:
            score = cached['semantic_score']
        if not math.isfinite(float(score)):
            nonfinite_scores += 1
        score = finite_score(score)
        cached['semantic_score'] = score
        rows[idx]['semantic_score'] = score
        rows[idx]['semantic_score_polygon_cached'] = score
        rows[idx]['use_lane_aux_in_score'] = effective_use_lane_aux
        all_scores.append(score)
        setattr(node, 'semantic_polygon_cached', cached)
        setattr(node, 'semantic_polygon_cached_history', history_payload)

    scores_arr = np.asarray([s for s in all_scores if np.isfinite(s)], dtype=float)
    num_nodes = int(totals['num_nodes'])
    num_vehicle = int(totals['num_vehicle_nodes'])
    num_ped = int(totals['num_pedestrian_nodes'])
    vehicle_checked = int(totals['vehicle_inside_drivable_count'] + totals['vehicle_outside_drivable_count'])
    vehicle_outside = int(totals['vehicle_outside_drivable_count'])
    lane_valid = int(totals['vehicle_lane_aux_valid_count'])
    lane_off = int(totals['vehicle_off_lane_aux_count'])
    pedestrian_checked = int(sum(row['valid_checked_count'] for row in rows if row['node_type'] == 'PEDESTRIAN'))
    ped_invalid_old = int(totals['ped_invalid_count'])
    ped_invalid_buffered = int(totals['ped_invalid_buffered_count'])
    ped_recovered = int(totals['ped_buffer_recovered_count'])
    ped_unknown = int(totals['ped_unknown_area_count'])

    too_sparse = bool(ped_arr.size > 0 and float(np.mean(ped_arr > 0)) < 0.01)
    too_aggressive = bool(ped_arr.size > 0 and float(np.mean(ped_arr)) > 0.5)

    env.semantic_polygon_cached = True
    env.semantic_polygon_cached_source = RULE_SOURCE
    env.semantic_polygon_cache_summary = {
        'split': args.split,
        'input_pkl': input_pkl,
        'output_pkl': output_pkl,
        'semantic_rule_source': RULE_SOURCE,
        'pedestrian_semantic_buffer_m': float(args.pedestrian_semantic_buffer_m),
        'vehicle_lane_aux_min_speed_mps': float(args.vehicle_lane_aux_min_speed_mps),
        'risk_lane_aux_weight': float(args.risk_lane_aux_weight),
        'use_lane_aux_in_score': effective_use_lane_aux,
    }
    save_env(env, output_pkl)

    summary = {
        'split': args.split,
        'input_pkl': input_pkl,
        'output_pkl': output_pkl,
        'semantic_rule_source': RULE_SOURCE,
        'pedestrian_layer_priority': 'ped_crossing/walkway override road_segment/lane/drivable_area',
        'pedestrian_semantic_buffer_m': float(args.pedestrian_semantic_buffer_m),
        'vehicle_lane_aux_min_speed_mps': float(args.vehicle_lane_aux_min_speed_mps),
        'risk_lane_aux_weight': float(args.risk_lane_aux_weight),
        'use_lane_aux_in_score_requested': bool(args.use_lane_aux_in_score),
        'use_lane_aux_in_score': effective_use_lane_aux,
        'num_scenes': len(env.scenes),
        'num_nodes': num_nodes,
        'num_vehicle_nodes': num_vehicle,
        'num_pedestrian_nodes': num_ped,
        'cache_length_matches_node_timesteps': int(length_mismatch_nodes) == 0,
        'num_nodes_with_length_mismatch': int(length_mismatch_nodes),
        'record_on_point_calls': int(query_stats['record_calls']),
        'record_on_point_cache_hits': int(query_stats['cache_hits']),
        'record_on_point_cache_misses': int(query_stats['cache_misses']),
        'record_on_point_layer_error_count': int(query_stats['layer_error_count']),
        'record_on_point_layer_errors': dict(query_stats['layer_errors']),
        'record_on_point_layer_error_messages': dict(query_stats['layer_error_messages']),
        'record_on_point_unsupported_layers': sorted(query_stats['unsupported_layers']),
        'vehicle_checked_points': vehicle_checked,
        'vehicle_outside_drivable_points': vehicle_outside,
        'vehicle_outside_drivable_ratio': float(vehicle_outside / max(vehicle_checked, 1)),
        'vehicle_lane_aux_valid_points': lane_valid,
        'vehicle_off_lane_aux_points': lane_off,
        'vehicle_off_lane_aux_ratio': float(lane_off / max(lane_valid, 1)),
        'vehicle_lane_aux_score_mean': float(np.mean(lane_arr)) if lane_arr.size else None,
        'vehicle_lane_aux_score_nonzero_ratio': float(np.mean(lane_arr > 0)) if lane_arr.size else None,
        'lane_aux_score_mean': float(np.mean(lane_arr)) if lane_arr.size else None,
        'lane_aux_score_nonzero_ratio': float(np.mean(lane_arr > 0)) if lane_arr.size else None,
        'speed_available': bool(totals['speed_available_vehicle_nodes'] > 0),
        'speed_unavailable_count': int(totals['speed_unavailable_count']),
        'pedestrian_checked_points': pedestrian_checked,
        'pedestrian_invalid_points_old_rule': ped_invalid_old,
        'pedestrian_invalid_points_buffered': ped_invalid_buffered,
        'pedestrian_invalid_ratio_old_rule': float(ped_invalid_old / max(pedestrian_checked, 1)),
        'pedestrian_invalid_ratio_buffered': float(ped_invalid_buffered / max(pedestrian_checked, 1)),
        'pedestrian_buffer_recovered_points': ped_recovered,
        'pedestrian_buffer_recovered_ratio': float(ped_recovered / max(ped_invalid_old, 1)),
        'pedestrian_unknown_area_points': ped_unknown,
        'pedestrian_unknown_area_ratio': float(ped_unknown / max(pedestrian_checked, 1)),
        'ped_on_walkway_points': int(totals['ped_on_walkway_count']),
        'ped_on_crosswalk_points': int(totals['ped_on_crosswalk_count']),
        'ped_on_ped_area_points': int(totals['ped_on_ped_area_count']),
        'ped_on_ped_area_buffered_points': int(totals['ped_on_ped_area_buffered_count']),
        'ped_near_ped_area_buffer_points': int(totals['ped_near_ped_area_buffer_count']),
        'ped_on_vehicle_area_points': int(totals['ped_on_vehicle_area_count']),
        'semantic_score_mean': float(np.mean(scores_arr)) if scores_arr.size else None,
        'semantic_score_max': float(np.max(scores_arr)) if scores_arr.size else None,
        'semantic_score_std': float(np.std(scores_arr)) if scores_arr.size else None,
        'semantic_score_nonzero_ratio': float(np.mean(scores_arr > 0)) if scores_arr.size else None,
        'semantic_score_nonfinite_count': int(nonfinite_scores),
        'pedestrian_semantic_score_mean': float(np.mean(ped_arr)) if ped_arr.size else None,
        'pedestrian_semantic_score_max': float(np.max(ped_arr)) if ped_arr.size else None,
        'pedestrian_semantic_score_nonzero_ratio': float(np.mean(ped_arr > 0)) if ped_arr.size else None,
        'vehicle_fallback_ratio': float(sum(vehicle_fallbacks.values()) / max(num_vehicle, 1)),
        'pedestrian_fallback_ratio': float(sum(pedestrian_fallbacks.values()) / max(num_ped, 1)),
        'overall_fallback_ratio': float(sum(fallback_reasons.values()) / max(num_nodes, 1)),
        'fallback_reasons_count': dict(fallback_reasons),
        'vehicle_fallback_reasons_count': dict(vehicle_fallbacks),
        'pedestrian_fallback_reasons_count': dict(pedestrian_fallbacks),
        'map_names': sorted(map_names),
        'too_sparse': too_sparse,
        'too_aggressive': too_aggressive,
        'lane_aux_too_sparse': lane_aux_too_sparse,
        'lane_aux_too_aggressive': lane_aux_too_aggressive,
        'should_run_smoke': bool(
            not too_sparse
            and not too_aggressive
            and not lane_aux_too_aggressive
            and int(nonfinite_scores) == 0
            and int(length_mismatch_nodes) == 0
        ),
        'should_train_20epoch': False,
        'first_round_stop_after_smoke': True,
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
    parser.add_argument('--pedestrian_semantic_buffer_m', type=float, default=0.5)
    parser.add_argument('--vehicle_lane_aux_min_speed_mps', type=float, default=0.5)
    parser.add_argument('--risk_lane_aux_weight', type=float, default=0.05)
    parser.add_argument('--use_lane_aux_in_score', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--round_xy_digits', type=int, default=3)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--summary_json', default=None)
    parser.add_argument('--scores_csv', default=None)
    parser.add_argument('--compare_vehicle_consistency', action='store_true')
    parser.add_argument('--compare_pedestrian_old_rule_consistency', action='store_true')
    parser.add_argument('--old_csv', default='results/semantic_polygon_debug/pedestrian_precompute_scores_val.csv')
    parser.add_argument('--new_csv', default='results/semantic_polygon_debug/ped_lane_precompute_scores_val.csv')
    parser.add_argument('--vehicle_consistency_json',
                        default='results/semantic_polygon_debug/ped_lane_vehicle_consistency.json')
    parser.add_argument('--pedestrian_consistency_json',
                        default='results/semantic_polygon_debug/ped_lane_pedestrian_old_rule_consistency.json')
    args = parser.parse_args()

    if args.compare_vehicle_consistency:
        compare_vehicle_consistency(resolve(args.old_csv), resolve(args.new_csv),
                                    resolve(args.vehicle_consistency_json))
        return
    if args.compare_pedestrian_old_rule_consistency:
        compare_pedestrian_old_rule_consistency(resolve(args.old_csv), resolve(args.new_csv),
                                                resolve(args.pedestrian_consistency_json))
        return

    missing = [name for name in ('input_pkl', 'output_pkl', 'split') if getattr(args, name) is None]
    if missing:
        raise ValueError('Missing required arguments for precompute: ' + ', '.join(missing))
    build_cache(args)


if __name__ == '__main__':
    main()
