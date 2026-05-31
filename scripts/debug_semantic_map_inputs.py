import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import dill
import numpy as np


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
TRAJECTRON_ROOT = os.path.join(PROJECT_ROOT, 'trajectron')
if TRAJECTRON_ROOT not in sys.path:
    sys.path.insert(0, TRAJECTRON_ROOT)


NUSCENES_MAP_NAMES = [
    'boston-seaport',
    'singapore-onenorth',
    'singapore-hollandvillage',
    'singapore-queenstown',
]


def load_environment(path):
    with open(path, 'rb') as f:
        try:
            return dill.load(f)
        except (TypeError, UnicodeDecodeError):
            f.seek(0)
            return dill.load(f, encoding='latin1')


def finite_xy(node, max_points=50):
    try:
        xy = node.get(np.array([node.first_timestep, node.last_timestep]), {'position': ['x', 'y']})
    except Exception:
        return np.empty((0, 2), dtype=float)
    xy = np.asarray(xy, dtype=float)
    xy = xy[np.isfinite(xy).all(axis=1)]
    return xy[:max_points]


def apply_homography(points, homography, formula):
    if points.size == 0:
        return np.empty((0, 2), dtype=float)
    h = np.asarray(homography, dtype=float)
    if formula == 'inv_homography':
        h = np.linalg.inv(h)
    points_h = np.concatenate([points[:, :2], np.ones((points.shape[0], 1), dtype=float)], axis=1)
    mapped = (h @ points_h.T).T
    return mapped[:, :2]


def bounds_stats(points, geomap, formula, channel=0):
    if geomap is None or not hasattr(geomap, 'data') or not hasattr(geomap, 'homography'):
        return {'points_inside_map_bounds': 0, 'points_outside_map_bounds': int(points.shape[0]),
                'points_inside_map_bounds_ratio': 0.0, 'candidate_mask_hit_ratio': None}
    data = np.asarray(geomap.data)
    pixels = apply_homography(points, geomap.homography, formula)
    px = np.rint(pixels[:, 0]).astype(int)
    py = np.rint(pixels[:, 1]).astype(int)
    inside = (px >= 0) & (py >= 0) & (px < data.shape[1]) & (py < data.shape[2])
    hit_ratio = None
    if data.ndim == 3 and 0 <= channel < data.shape[0] and np.any(inside):
        hit_ratio = float(np.mean(data[channel, px[inside], py[inside]] > 0))
    return {
        'points_inside_map_bounds': int(np.sum(inside)),
        'points_outside_map_bounds': int(np.sum(~inside)),
        'points_inside_map_bounds_ratio': float(np.mean(inside)) if inside.size else 0.0,
        'candidate_mask_hit_ratio': hit_ratio,
    }


def infer_vehicle_channel_semantics():
    process_path = os.path.join(PROJECT_ROOT, 'experiments', 'nuScenes', 'process_data.py')
    try:
        with open(process_path, 'r', encoding='utf-8') as f:
            text = f.read()
    except UnicodeDecodeError:
        with open(process_path, 'r', encoding='latin1') as f:
            text = f.read()
    if "map_mask_vehicle = np.stack((np.max(map_mask[:3]" in text:
        return {
            'source': 'experiments/nuScenes/process_data.py',
            'confirmed': True,
            'channels': {
                '0': 'union(lane, road_segment, drivable_area)',
                '1': 'road_divider',
                '2': 'lane_divider',
            },
            'recommended_drivable_channel': 0,
            'note': 'channel 0 is a drivable-like union, not pure nuScenes drivable_area.',
        }
    return {
        'source': 'experiments/nuScenes/process_data.py',
        'confirmed': False,
        'channels': {},
        'recommended_drivable_channel': None,
        'note': 'vehicle channel construction could not be confirmed from preprocessing source.',
    }


def save_overlay(path, geomap, points, formula, channel=0, title=''):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:
        return f'matplotlib unavailable: {exc}'
    data = np.asarray(geomap.data)
    pixels = apply_homography(points, geomap.homography, formula)
    px = np.rint(pixels[:, 0]).astype(int)
    py = np.rint(pixels[:, 1]).astype(int)
    inside_bounds = (px >= 0) & (py >= 0) & (px < data.shape[1]) & (py < data.shape[2])
    inside_drivable = np.zeros_like(inside_bounds, dtype=bool)
    inside_drivable[inside_bounds] = data[channel, px[inside_bounds], py[inside_bounds]] > 0

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(data[channel].T, origin='lower', cmap='gray')
    if np.any(inside_drivable):
        ax.scatter(px[inside_drivable], py[inside_drivable], s=14, c='lime', label='inside drivable')
    outside = inside_bounds & ~inside_drivable
    if np.any(outside):
        ax.scatter(px[outside], py[outside], s=16, c='red', label='outside drivable')
    if np.any(~inside_bounds):
        ax.scatter(px[~inside_bounds], py[~inside_bounds], s=16, c='orange', label='out of bounds')
    ax.set_title(title)
    ax.legend(loc='upper right')
    ax.set_xlim(0, data.shape[1])
    ax.set_ylim(0, data.shape[2])
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return None


def main():
    data_path = os.path.join(PROJECT_ROOT, 'experiments', 'processed', 'nuScenes_val_mini_full.pkl')
    output_dir = os.path.join(PROJECT_ROOT, 'results', 'semantic_debug')
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    env = load_environment(data_path)

    xy_values = []
    node_type_counts = Counter()
    map_summaries = {}
    formula_totals = defaultdict(lambda: {'inside': 0, 'outside': 0, 'hit_values': []})
    overlay_paths = []
    overlay_errors = []
    num_agents_checked = 0

    channel_semantics = infer_vehicle_channel_semantics()
    candidate_channel = channel_semantics.get('recommended_drivable_channel')
    if candidate_channel is None:
        candidate_channel = 0

    for scene_idx, scene in enumerate(env.scenes):
        if scene.map:
            for key, geomap in scene.map.items():
                data = np.asarray(geomap.data)
                channel_ratios = []
                if data.ndim == 3:
                    for channel in range(data.shape[0]):
                        channel_ratios.append(float(np.mean(data[channel] > 0)))
                map_summaries.setdefault(str(key), {
                    'map_shape': list(data.shape),
                    'num_channels': int(data.shape[0]) if data.ndim == 3 else None,
                    'channel_nonzero_ratio': channel_ratios,
                    'description': getattr(geomap, 'description', None),
                    'homography': np.asarray(getattr(geomap, 'homography', [])).tolist(),
                    'map_resolution': 'processed_homography_pixels_per_scene_unit',
                    'map_origin': 'unknown_processed_scene_local_origin',
                })

        for node in scene.nodes:
            xy = finite_xy(node)
            if xy.size == 0:
                continue
            num_agents_checked += 1
            node_type_counts[str(node.type)] += 1
            xy_values.append(xy)
            if str(node.type) == 'VEHICLE' and scene.map and node.type in scene.map:
                geomap = scene.map[node.type]
                for formula in ['homography', 'inv_homography']:
                    stats = bounds_stats(xy, geomap, formula, candidate_channel)
                    formula_totals[formula]['inside'] += stats['points_inside_map_bounds']
                    formula_totals[formula]['outside'] += stats['points_outside_map_bounds']
                    if stats['candidate_mask_hit_ratio'] is not None:
                        formula_totals[formula]['hit_values'].append(stats['candidate_mask_hit_ratio'])
                if len(overlay_paths) < 5:
                    out_path = os.path.join(output_dir, f'scene_map_points_overlay_{len(overlay_paths) + 1}.png')
                    err = save_overlay(out_path, geomap, xy, 'homography', candidate_channel,
                                       title=f'scene={scene.name} node={node.id}')
                    if err:
                        overlay_errors.append(err)
                    else:
                        overlay_paths.append(os.path.relpath(out_path, PROJECT_ROOT))

    all_xy = np.concatenate(xy_values, axis=0) if xy_values else np.empty((0, 2), dtype=float)
    formula_summary = {}
    for formula, values in formula_totals.items():
        total = values['inside'] + values['outside']
        formula_summary[formula] = {
            'points_inside_map_bounds': int(values['inside']),
            'points_outside_map_bounds': int(values['outside']),
            'points_inside_map_bounds_ratio': float(values['inside'] / total) if total else 0.0,
            'candidate_mask_hit_ratio_mean': float(np.mean(values['hit_values'])) if values['hit_values'] else None,
        }

    selected_formula = 'unknown'
    if formula_summary:
        selected_formula = max(formula_summary, key=lambda k: formula_summary[k]['points_inside_map_bounds_ratio'])
        if formula_summary[selected_formula]['points_inside_map_bounds_ratio'] < 0.8:
            selected_formula = 'unknown'

    can_init_nuscenes_map = False
    nusc_map_error = None
    try:
        from nuscenes.map_expansion.map_api import NuScenesMap  # noqa: F401
        can_init_nuscenes_map = True
    except Exception as exc:
        nusc_map_error = str(exc)

    payload = {
        'data_path': os.path.relpath(data_path, PROJECT_ROOT),
        'has_agent_xy': bool(all_xy.size > 0),
        'xy_frame_guess': 'local' if all_xy.size and float(np.nanmax(all_xy)) < 1000.0 else 'unknown',
        'has_scene_id': True,
        'has_map_name': False,
        'available_map_names': NUSCENES_MAP_NAMES,
        'num_agents_checked': int(num_agents_checked),
        'num_vehicle_agents': int(node_type_counts.get('VEHICLE', 0)),
        'num_pedestrian_agents': int(node_type_counts.get('PEDESTRIAN', 0)),
        'xy_min': all_xy.min(axis=0).tolist() if all_xy.size else None,
        'xy_max': all_xy.max(axis=0).tolist() if all_xy.size else None,
        'can_initialize_nuscenes_map': can_init_nuscenes_map,
        'nuscenes_map_import_error': nusc_map_error,
        'map_summaries': map_summaries,
        'vehicle_channel_semantics': channel_semantics,
        'unknown_drivable_channel': not bool(channel_semantics.get('confirmed')),
        'candidate_drivable_channel': channel_semantics.get('recommended_drivable_channel'),
        'xy_to_pixel_formula_candidates': formula_summary,
        'selected_xy_to_pixel_formula': selected_formula,
        'xy_to_pixel_formula': {
            'homography': 'pixel_xy = (H @ [scene_local_x, scene_local_y, 1])[:2], matching GeometricMap.to_map_points',
            'inv_homography': 'pixel_xy = (inv(H) @ [scene_local_x, scene_local_y, 1])[:2]',
        },
        'overlay_paths': overlay_paths,
        'overlay_errors': overlay_errors,
        'fallback_reason': None if selected_formula != 'unknown' and channel_semantics.get('confirmed') else 'unconfirmed_channel_or_coordinate_mapping',
        'semantic_gate_ready': bool(selected_formula != 'unknown' and channel_semantics.get('confirmed')),
    }
    json_path = os.path.join(PROJECT_ROOT, 'results', 'semantic_map_input_debug.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f'Wrote semantic map input debug JSON: {json_path}')
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
