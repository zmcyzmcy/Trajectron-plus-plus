import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
OUTPUT_DIR = 'results/semantic_rule_calibration'
KEY_FIELDS = ['scene_id', 'node_id', 'node_type', 'timestep']
LABEL_FIELDS = set(KEY_FIELDS + [
    'baseline_ADE',
    'baseline_FDE',
    'high_error_label',
    'high_error_threshold',
    'fallback_reason',
    'semantic_rule_source',
])


class LinearCalibrator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)


class MLPCalibrator(nn.Module):
    def __init__(self, input_dim, hidden_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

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


def load_alignment_report(output_dir, min_match_rate):
    path = os.path.join(output_dir, 'feature_error_alignment_report.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f'missing alignment report: {path}')
    with open(path, 'r', encoding='utf-8') as f:
        report = json.load(f)
    train_rate = float(report.get('train', {}).get('match_rate', 0.0))
    if train_rate < min_match_rate:
        raise RuntimeError(f'Calibrator training blocked: train match_rate {train_rate:.6f} < {min_match_rate:.6f}')
    return report


def feature_columns(rows):
    columns = []
    for column in rows[0].keys():
        if column in LABEL_FIELDS:
            continue
        if column.startswith('calibration_'):
            continue
        if any(maybe_float(row.get(column)) is not None for row in rows):
            columns.append(column)
    return columns


def build_matrix(rows, columns, node_types):
    values = []
    missing_counts = {column: 0 for column in columns}
    for row in rows:
        item = []
        for column in columns:
            value = maybe_float(row.get(column))
            missing = value is None
            if missing:
                missing_counts[column] += 1
                value = 0.0
            item.append(float(value))
            item.append(1.0 if missing else 0.0)
        for node_type in node_types:
            item.append(1.0 if row.get('node_type') == node_type else 0.0)
        values.append(item)
    expanded_columns = []
    for column in columns:
        expanded_columns.append(column)
        expanded_columns.append(f'{column}__missing')
    expanded_columns.extend([f'node_type__{node_type}' for node_type in node_types])
    return np.asarray(values, dtype=np.float32), expanded_columns, missing_counts


def labels(rows):
    y = []
    keep = []
    for idx, row in enumerate(rows):
        value = maybe_float(row.get('high_error_label'))
        if value is None:
            continue
        y.append(int(value))
        keep.append(idx)
    return np.asarray(y, dtype=np.float32), keep


def subset(rows, keep):
    return [rows[idx] for idx in keep]


def standardize(train_x, val_x):
    mean = train_x.mean(axis=0) if train_x.size else np.zeros((train_x.shape[1],), dtype=np.float32)
    std = train_x.std(axis=0) if train_x.size else np.ones((train_x.shape[1],), dtype=np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return (train_x - mean) / std, (val_x - mean) / std, mean.astype(np.float32), std


def train_model(model, train_x, train_y, epochs=500, lr=0.01):
    x = torch.as_tensor(train_x, dtype=torch.float32)
    y = torch.as_tensor(train_y, dtype=torch.float32)
    pos = float(y.sum().item())
    neg = float(y.numel() - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
    return model


def predict_proba(model, x):
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(x, dtype=torch.float32))
        return torch.sigmoid(logits).cpu().numpy().reshape(-1)


def metric_payload(y_true, prob):
    y_true = np.asarray(y_true, dtype=int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= 0.5).astype(int)
    payload = {
        'ROC-AUC': None,
        'PR-AUC': None,
        'average_precision': None,
        'accuracy': float(accuracy_score(y_true, pred)) if y_true.size else None,
        'precision': float(precision_score(y_true, pred, zero_division=0)) if y_true.size else None,
        'recall': float(recall_score(y_true, pred, zero_division=0)) if y_true.size else None,
        'F1': float(f1_score(y_true, pred, zero_division=0)) if y_true.size else None,
        'confusion_matrix': confusion_matrix(y_true, pred, labels=[0, 1]).tolist() if y_true.size else None,
    }
    if len(np.unique(y_true)) == 2:
        payload['ROC-AUC'] = float(roc_auc_score(y_true, prob))
        ap = float(average_precision_score(y_true, prob))
        payload['PR-AUC'] = ap
        payload['average_precision'] = ap
    return payload


def can_train_group(rows, min_samples):
    y, _ = labels(rows)
    return len(rows) >= min_samples and y.size >= min_samples and len(np.unique(y)) == 2


def train_bundle(train_rows, val_rows, feature_cols, node_types, model_kind, separate, args):
    groups = sorted({row['node_type'] for row in train_rows}) if separate else ['ALL']
    bundle = {
        'model_kind': model_kind,
        'separate_by_node_type': separate,
        'feature_columns': feature_cols,
        'node_types': node_types,
        'expanded_columns_by_group': {},
        'groups': {},
    }
    metrics = {}
    all_val_y = []
    all_val_prob = []
    for group in groups:
        group_train = [row for row in train_rows if row['node_type'] == group] if separate else train_rows
        group_val = [row for row in val_rows if row['node_type'] == group] if separate else val_rows
        train_y, train_keep = labels(group_train)
        val_y, val_keep = labels(group_val)
        group_train = subset(group_train, train_keep)
        group_val = subset(group_val, val_keep)
        train_x, expanded, _ = build_matrix(group_train, feature_cols, node_types if not separate else [])
        val_x, _, _ = build_matrix(group_val, feature_cols, node_types if not separate else [])
        train_x, val_x, mean, std = standardize(train_x, val_x)
        model = LinearCalibrator(train_x.shape[1]) if model_kind == 'linear' else MLPCalibrator(train_x.shape[1])
        model = train_model(model, train_x, train_y, epochs=args.epochs, lr=args.learning_rate)
        prob = predict_proba(model, val_x) if val_x.size else np.asarray([], dtype=float)
        metrics[group] = metric_payload(val_y, prob)
        all_val_y.extend(val_y.tolist())
        all_val_prob.extend(prob.tolist())
        bundle['expanded_columns_by_group'][group] = expanded
        bundle['groups'][group] = {
            'state_dict': model.state_dict(),
            'input_dim': train_x.shape[1],
            'mean': mean,
            'std': std,
            'train_rows': len(group_train),
            'val_rows': len(group_val),
        }
    metrics['overall'] = metric_payload(np.asarray(all_val_y, dtype=int), np.asarray(all_val_prob, dtype=float))
    return bundle, metrics


def write_weights(path, bundle):
    rows = []
    if bundle['model_kind'] != 'linear':
        return
    for group, payload in bundle['groups'].items():
        weight = payload['state_dict']['linear.weight'].detach().cpu().numpy().reshape(-1)
        bias = float(payload['state_dict']['linear.bias'].detach().cpu().numpy().reshape(-1)[0])
        columns = bundle['expanded_columns_by_group'][group]
        for column, value in zip(columns, weight):
            rows.append({'group': group, 'feature': column, 'weight': float(value), 'bias': bias})
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['group', 'feature', 'weight', 'bias'])
        writer.writeheader()
        writer.writerows(rows)


def write_report(path, metrics, weights_path, missing_counts, separate, alignment):
    top_pos = []
    top_neg = []
    if os.path.exists(weights_path):
        with open(weights_path, newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        rows = [row for row in rows if not row['feature'].endswith('__missing') and not row['feature'].startswith('node_type__')]
        rows.sort(key=lambda row: float(row['weight']), reverse=True)
        top_pos = rows[:10]
        top_neg = list(reversed(rows[-10:]))
    lines = [
        '# Semantic Rule Calibration Report',
        '',
        '## Data',
        f'- Separate node-type calibrators: {separate}',
        f'- Train match rate: {alignment.get("train", {}).get("match_rate")}',
        f'- Val match rate: {alignment.get("val", {}).get("match_rate")}',
        '- Test semantic cached pkl unavailable: test feature extraction and calibrated test scores are skipped unless a sidecar test feature source is provided later.',
        '- Train labels based on in-sample baseline predictions; validation labels based on held-out validation predictions.',
        '',
        '## Metrics',
        '```json',
        json.dumps(metrics, indent=2, ensure_ascii=False),
        '```',
        '',
        '## Top Positive Rules',
    ]
    lines.extend([f"- {row['group']} {row['feature']}: {float(row['weight']):.6f}" for row in top_pos] or ['- none'])
    lines.append('')
    lines.append('## Top Negative / Safety Rules')
    lines.extend([f"- {row['group']} {row['feature']}: {float(row['weight']):.6f}" for row in top_neg] or ['- none'])
    lines.append('')
    lines.append('## Missing Feature Counts')
    lines.append('```json')
    lines.append(json.dumps(missing_counts, indent=2, ensure_ascii=False))
    lines.append('```')
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', default=OUTPUT_DIR)
    parser.add_argument('--min_match_rate', type=float, default=0.95)
    parser.add_argument('--min_group_samples', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--learning_rate', type=float, default=0.01)
    args = parser.parse_args()

    output_dir = resolve(args.output_dir)
    alignment = load_alignment_report(output_dir, args.min_match_rate)
    train_rows = read_csv(os.path.join(output_dir, 'semantic_rule_features_with_labels_train.csv'))
    val_rows = read_csv(os.path.join(output_dir, 'semantic_rule_features_with_labels_val.csv'))
    if not train_rows or not val_rows:
        raise RuntimeError('train/val labeled feature CSVs must be non-empty')
    feature_cols = feature_columns(train_rows + val_rows)
    node_types = sorted({row['node_type'] for row in train_rows + val_rows})
    separate = all(can_train_group([row for row in train_rows if row['node_type'] == node_type], args.min_group_samples)
                   for node_type in node_types)
    _, _, missing_counts = build_matrix(train_rows + val_rows, feature_cols, node_types)

    linear_bundle, linear_metrics = train_bundle(train_rows, val_rows, feature_cols, node_types, 'linear', separate, args)
    mlp_bundle, mlp_metrics = train_bundle(train_rows, val_rows, feature_cols, node_types, 'mlp', separate, args)
    torch.save(linear_bundle, os.path.join(output_dir, 'calibrator_linear.pt'))
    torch.save(mlp_bundle, os.path.join(output_dir, 'calibrator_mlp.pt'))
    metrics = {
        'split_policy': 'train_fit_val_validate',
        'separate_by_node_type': separate,
        'linear': linear_metrics,
        'mlp': mlp_metrics,
        'missing_counts': missing_counts,
    }
    with open(os.path.join(output_dir, 'calibrator_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    weights_path = os.path.join(output_dir, 'calibrator_weights.csv')
    write_weights(weights_path, linear_bundle)
    write_report(os.path.join(output_dir, 'semantic_rule_calibration_report.md'),
                 metrics, weights_path, missing_counts, separate, alignment)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
