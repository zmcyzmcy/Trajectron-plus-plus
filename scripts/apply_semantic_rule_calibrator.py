import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
OUTPUT_DIR = 'results/semantic_rule_calibration'
KEY_FIELDS = ['scene_id', 'node_id', 'node_type', 'timestep']


class LinearCalibrator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)


class MLPCalibrator(nn.Module):
    def __init__(self, input_dim, hidden_dim=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def maybe_float(value):
    try:
        if value in (None, '', 'NA'):
            return None
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def build_matrix(rows, columns, node_types, include_one_hot):
    values = []
    for row in rows:
        item = []
        for column in columns:
            value = maybe_float(row.get(column))
            missing = value is None
            item.append(0.0 if missing else float(value))
            item.append(1.0 if missing else 0.0)
        if include_one_hot:
            for node_type in node_types:
                item.append(1.0 if row.get('node_type') == node_type else 0.0)
        values.append(item)
    return np.asarray(values, dtype=np.float32)


def load_model(bundle, group):
    payload = bundle['groups'][group]
    if bundle['model_kind'] == 'linear':
        model = LinearCalibrator(payload['input_dim'])
    else:
        model = MLPCalibrator(payload['input_dim'])
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model, payload


def apply_bundle(bundle, rows):
    output = []
    for group in sorted(bundle['groups'].keys()):
        group_rows = rows if group == 'ALL' else [row for row in rows if row.get('node_type') == group]
        if not group_rows:
            continue
        include_one_hot = not bundle.get('separate_by_node_type', False)
        x = build_matrix(group_rows, bundle['feature_columns'], bundle['node_types'], include_one_hot)
        model, payload = load_model(bundle, group)
        x = (x - payload['mean']) / payload['std']
        with torch.no_grad():
            prob = torch.sigmoid(model(torch.as_tensor(x, dtype=torch.float32))).cpu().numpy().reshape(-1)
        for row, score in zip(group_rows, prob):
            raw = row.get('semantic_score', row.get('original_semantic_score', ''))
            output.append({
                'scene_id': row.get('scene_id'),
                'node_id': row.get('node_id'),
                'node_type': row.get('node_type'),
                'timestep': row.get('timestep'),
                'semantic_score': raw,
                'semantic_score_calibrated': float(score),
            })
    output.sort(key=lambda row: (str(row['scene_id']), str(row['node_type']), str(row['node_id']), int(float(row['timestep']))))
    return output


def write_csv(path, rows):
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    fields = KEY_FIELDS + ['semantic_score', 'semantic_score_calibrated']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def update_test_status(output_dir):
    path = os.path.join(output_dir, 'test_status.json')
    status = {}
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            status = json.load(f)
    status.update({
        'calibrated_semantic_scores_test': 'not_generated',
        'test_apply': 'skipped',
        'test_apply_reason': status.get('reason') or 'test semantic cached pkl unavailable',
    })
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(status, f, indent=2, ensure_ascii=False)


def append_report(output_dir):
    path = os.path.join(output_dir, 'semantic_rule_calibration_report.md')
    with open(path, 'a', encoding='utf-8') as f:
        f.write('\n## Apply Status\n')
        f.write('- Generated calibrated semantic scores for train and val.\n')
        f.write('- Test calibrated scores were not generated because test semantic cached pkl is unavailable.\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', default=OUTPUT_DIR)
    parser.add_argument('--calibrator', default='calibrator_linear.pt')
    args = parser.parse_args()

    output_dir = resolve(args.output_dir)
    bundle = torch.load(os.path.join(output_dir, args.calibrator), map_location='cpu', weights_only=False)
    for split in ['train', 'val']:
        rows = read_csv(os.path.join(output_dir, f'semantic_rule_features_{split}.csv'))
        calibrated = apply_bundle(bundle, rows)
        write_csv(os.path.join(output_dir, f'calibrated_semantic_scores_{split}.csv'), calibrated)
    update_test_status(output_dir)
    append_report(output_dir)
    print(json.dumps({'train_val_apply': 'completed', 'test_apply': 'skipped'}, indent=2))


if __name__ == '__main__':
    main()
