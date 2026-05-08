import argparse
import os
import shutil
import sys

import dill


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
NUSCENES_SDK_PATH = os.path.join(PROJECT_ROOT, 'experiments', 'nuScenes', 'devkit', 'python-sdk')
TRAJECTRON_PATH = os.path.join(PROJECT_ROOT, 'trajectron')
sys.path.insert(0, NUSCENES_SDK_PATH)
sys.path.insert(0, TRAJECTRON_PATH)

from nuscenes.utils.splits import create_splits_scenes  # noqa: E402


def resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))


def load_scene_ids(path):
    with open(path, 'rb') as f:
        env = dill.load(f, encoding='latin1')
    return sorted(str(scene.name) for scene in env.scenes)


def official_mini_val_ids():
    return sorted(str(int(name.replace('scene-', ''))) for name in create_splits_scenes()['mini_val'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',
                        default=os.path.join('experiments', 'processed', 'nuScenes_test_mini_full.pkl'),
                        help='Existing legacy mini test pkl. In this repo it should correspond to official mini_val.')
    parser.add_argument('--target',
                        default=os.path.join('experiments', 'processed', 'nuScenes_val_mini_full.pkl'),
                        help='Validation alias pkl to create.')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite target if it already exists.')
    parser.add_argument('--skip_check', action='store_true', help='Skip official mini_val scene-id verification.')
    args = parser.parse_args()

    source = resolve_path(args.source)
    target = resolve_path(args.target)

    if not os.path.exists(source):
        raise FileNotFoundError(f'Source pkl not found: {source}')
    if os.path.exists(target) and not args.overwrite:
        print(f'Target already exists, leaving it unchanged: {target}')
        return

    if not args.skip_check:
        source_ids = load_scene_ids(source)
        expected_ids = official_mini_val_ids()
        print(f'Source scene ids: {source_ids}')
        print(f'Official mini_val ids: {expected_ids}')
        if source_ids != expected_ids:
            raise RuntimeError(
                'Source pkl scene ids do not match official mini_val. '
                'Refusing to create validation alias. Use --skip_check only if you are certain.'
            )

    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy2(source, target)
    print(f'Created mini validation alias:\n  {source}\n  -> {target}')


if __name__ == '__main__':
    main()
