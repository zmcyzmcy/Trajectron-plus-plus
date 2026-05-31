import argparse
import json
import os
from pathlib import Path


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
MAP_NAMES = [
    'boston-seaport',
    'singapore-onenorth',
    'singapore-hollandvillage',
    'singapore-queenstown',
]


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


def patch_matplotlib_style():
    try:
        import matplotlib.style as mpl_style
        original_use = mpl_style.use

        def use_compat(style):
            if style == 'seaborn-whitegrid':
                return original_use('seaborn-v0_8-whitegrid')
            return original_use(style)

        mpl_style.use = use_compat
        return 'matplotlib_style_patch'
    except Exception:
        return 'none'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataroot', default='experiments/nuScenes')
    parser.add_argument('--output', default='results/semantic_polygon_debug/nuscenes_map_api_debug.json')
    args = parser.parse_args()

    output_path = resolve(args.output)
    Path(os.path.dirname(output_path)).mkdir(parents=True, exist_ok=True)
    dataroot = resolve_map_dataroot(args.dataroot)
    payload = {
        'can_import_nuscenes_map': False,
        'can_initialize_maps': False,
        'available_map_names': MAP_NAMES,
        'initialized_map_names': [],
        'dataroot': dataroot,
        'error': None,
        'fix_applied': 'none',
    }

    try:
        payload['fix_applied'] = patch_matplotlib_style()
        from nuscenes.map_expansion.map_api import NuScenesMap
        payload['can_import_nuscenes_map'] = True
        for map_name in MAP_NAMES:
            NuScenesMap(dataroot=dataroot, map_name=map_name)
            payload['initialized_map_names'].append(map_name)
        payload['can_initialize_maps'] = len(payload['initialized_map_names']) == len(MAP_NAMES)
    except Exception as exc:
        payload['error'] = str(exc)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
