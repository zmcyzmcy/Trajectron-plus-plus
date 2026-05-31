import argparse
import json
import os
import sys
from pathlib import Path

import dill
import numpy as np


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
TRAJECTRON_ROOT = os.path.join(PROJECT_ROOT, 'trajectron')
if TRAJECTRON_ROOT not in sys.path:
    sys.path.insert(0, TRAJECTRON_ROOT)


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def resolve_map_dataroot(dataroot):
    root = resolve(dataroot)
    if os.path.exists(os.path.join(root, 'maps')):
        return root
    candidate = os.path.join(root, 'v1.0-mini')
    if os.path.exists(os.path.join(candidate, 'maps')):
        return candidate
    return root


def resolve_nuscenes_dataroot(dataroot, version):
    root = resolve(dataroot)
    if os.path.exists(os.path.join(root, version, 'category.json')):
        return root
    candidate = os.path.join(root, version)
    if os.path.exists(os.path.join(candidate, version, 'category.json')):
        return candidate
    return root


def patch_matplotlib_style():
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


def load_env(path):
    with open(path, 'rb') as f:
        try:
            return dill.load(f)
        except (TypeError, UnicodeDecodeError):
            f.seek(0)
            return dill.load(f, encoding='latin1')


def get_global_xy(node):
    try:
        xy = node.get(np.array([node.first_timestep, node.last_timestep]), {'global_position': ['x', 'y']})
    except Exception:
        return np.empty((0, 2), dtype=float)
    xy = np.asarray(xy, dtype=float)
    return xy[np.isfinite(xy).all(axis=1)]


def get_local_xy(node):
    try:
        xy = node.get(np.array([node.first_timestep, node.last_timestep]), {'position': ['x', 'y']})
    except Exception:
        return np.empty((0, 2), dtype=float)
    xy = np.asarray(xy, dtype=float)
    return xy[np.isfinite(xy).all(axis=1)]


def map_bounds_check(dataroot, scene_map_points):
    patch_matplotlib_style()
    from nuscenes.map_expansion.map_api import NuScenesMap
    checked = 0
    hit = 0
    errors = []
    maps = {}
    for map_name, points in scene_map_points.items():
        try:
            maps[map_name] = NuScenesMap(dataroot=dataroot, map_name=map_name)
        except Exception as exc:
            errors.append(f'{map_name}: {exc}')
            continue
        nusc_map = maps[map_name]
        for x, y in points[:500]:
            checked += 1
            try:
                layers = nusc_map.layers_on_point(float(x), float(y))
                hit += int(any(bool(v) for v in layers.values()))
            except Exception:
                errors.append(f'layers_on_point_failed:{map_name}')
    return checked, hit, errors


def annotation_match_check(dataroot, version, env):
    try:
        patch_matplotlib_style()
        from nuscenes.nuscenes import NuScenes
        nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
        ann_by_token = {item['token']: item for item in nusc.sample_annotation}
        ego_by_token = {item['token']: item for item in nusc.ego_pose}
    except Exception as exc:
        return 'unavailable', None, None, [str(exc)]

    errors = []
    checked_errors = []
    for scene in env.scenes:
        for node in scene.nodes:
            tokens = getattr(node, 'semantic_annotation_tokens', None)
            if not tokens or not hasattr(node.data, 'tree_header_lookup') or 'global_position' not in node.data.tree_header_lookup:
                continue
            global_xy = get_global_xy(node)
            for idx, token in enumerate(tokens[:len(global_xy)]):
                try:
                    if node.id == 'ego':
                        rec = ego_by_token[token]
                    else:
                        rec = ann_by_token[token]
                    gt_xy = np.asarray(rec['translation'][:2], dtype=float)
                    checked_errors.append(float(np.linalg.norm(global_xy[idx] - gt_xy)))
                except Exception as exc:
                    errors.append(str(exc))
                if len(checked_errors) >= 500:
                    break
            if len(checked_errors) >= 500:
                break
        if len(checked_errors) >= 500:
            break
    if checked_errors:
        return 'annotation_match', float(np.mean(checked_errors)), float(np.max(checked_errors)), errors[:10]
    return 'unavailable', None, None, errors[:10]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='experiments/processed')
    parser.add_argument('--eval_data_dict', default='nuScenes_val_mini_full_semantic.pkl')
    parser.add_argument('--dataroot', default='experiments/nuScenes')
    parser.add_argument('--version', default='v1.0-mini')
    parser.add_argument('--output', default='results/semantic_polygon_debug/global_xy_metadata_debug.json')
    args = parser.parse_args()

    data_path = resolve(os.path.join(args.data_dir, args.eval_data_dict))
    output_path = resolve(args.output)
    Path(os.path.dirname(output_path)).mkdir(parents=True, exist_ok=True)

    payload = {
        'data_path': data_path,
        'data_dict_path': data_path,
        'has_map_name': False,
        'has_global_xy': False,
        'has_local_xy': False,
        'num_scenes_checked': 0,
        'num_nodes_checked': 0,
        'map_names_found': [],
        'global_xy_range': None,
        'local_xy_range': None,
        'can_match_scene_to_map': False,
        'global_reconstruction_method': None,
        'global_xy_validation_level': 'unavailable',
        'mean_error': None,
        'max_error': None,
        'annotation_match_threshold': {'mean_error_m': 0.5, 'max_error_m': 2.0},
        'map_bounds_checked_points': 0,
        'map_bounds_hit_points': 0,
        'map_bounds_hit_ratio': None,
        'fallback_reason': None,
    }

    if not os.path.exists(data_path):
        payload['fallback_reason'] = 'semantic_pkl_not_found'
    else:
        env = load_env(data_path)
        debug_limit = getattr(env, 'semantic_metadata_debug_limit', None)
        payload['semantic_metadata_debug_limit'] = debug_limit
        payload['semantic_metadata_is_full_mini'] = debug_limit is None
        payload['semantic_metadata_version'] = getattr(env, 'semantic_metadata_version', None)
        global_points = []
        local_points = []
        scene_map_points = {}
        map_names = set()
        methods = set()
        for scene in env.scenes:
            payload['num_scenes_checked'] += 1
            map_name = getattr(scene, 'map_name', None)
            method = getattr(scene, 'global_reconstruction_method', None)
            if method:
                methods.add(method)
            if map_name:
                map_names.add(map_name)
                scene_map_points.setdefault(map_name, [])
            for node in scene.nodes:
                payload['num_nodes_checked'] += 1
                gxy = get_global_xy(node)
                lxy = get_local_xy(node)
                if gxy.size:
                    global_points.append(gxy)
                    if map_name:
                        scene_map_points[map_name].extend(gxy[:20])
                if lxy.size:
                    local_points.append(lxy)
        payload['has_map_name'] = bool(map_names)
        payload['has_global_xy'] = bool(global_points)
        payload['has_local_xy'] = bool(local_points)
        payload['map_names_found'] = sorted(map_names)
        payload['global_reconstruction_method'] = sorted(methods) if methods else None
        if global_points:
            arr = np.concatenate(global_points, axis=0)
            payload['global_xy_range'] = {'min': arr.min(axis=0).tolist(), 'max': arr.max(axis=0).tolist()}
        if local_points:
            arr = np.concatenate(local_points, axis=0)
            payload['local_xy_range'] = {'min': arr.min(axis=0).tolist(), 'max': arr.max(axis=0).tolist()}

        level, mean_error, max_error, errors = annotation_match_check(resolve_nuscenes_dataroot(args.dataroot, args.version),
                                                                      args.version,
                                                                      env)
        payload['global_xy_validation_level'] = level
        payload['mean_error'] = mean_error
        payload['max_error'] = max_error
        payload['annotation_match_errors'] = errors
        if level != 'annotation_match':
            checked, hit, bounds_errors = map_bounds_check(resolve_map_dataroot(args.dataroot), scene_map_points)
            payload['map_bounds_checked_points'] = checked
            payload['map_bounds_hit_points'] = hit
            payload['map_bounds_hit_ratio'] = float(hit / checked) if checked else None
            payload['map_bounds_errors'] = bounds_errors[:10]
            if checked > 0:
                payload['global_xy_validation_level'] = 'map_bounds_only'
        payload['can_match_scene_to_map'] = payload['has_map_name'] and payload['has_global_xy']
        if not payload['can_match_scene_to_map']:
            payload['fallback_reason'] = 'missing_map_name_or_global_xy'

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
