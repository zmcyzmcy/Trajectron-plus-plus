import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
OUTPUT_DIR = 'results/semantic_rule_calibration'
KEY_FIELDS = ['scene_id', 'node_id', 'node_type', 'timestep']


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple(str(row.get(field, '')) for field in KEY_FIELDS)


def write_csv(path, rows, fieldnames):
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{field: row.get(field, '') for field in fieldnames} for row in rows])


def maybe_float(value):
    try:
        if value in (None, '', 'NA'):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def merge_split(output_dir, split):
    feature_path = os.path.join(output_dir, f'semantic_rule_features_{split}.csv')
    error_path = os.path.join(output_dir, f'baseline_per_sample_errors_{split}.csv')
    features = read_csv(feature_path)
    errors = read_csv(error_path)
    error_by_key = {key(row): row for row in errors}
    feature_keys = {key(row) for row in features}
    error_keys = set(error_by_key.keys())
    matched_rows = []
    for row in features:
        err = error_by_key.get(key(row))
        if err is None:
            continue
        merged = dict(row)
        merged['baseline_ADE'] = err.get('baseline_ADE', '')
        merged['baseline_FDE'] = err.get('baseline_FDE', '')
        matched_rows.append(merged)
    matched_keys = {key(row) for row in matched_rows}
    report = {
        'split': split,
        'feature_rows': len(features),
        'error_rows': len(errors),
        'matched_rows': len(matched_rows),
        'unmatched_feature_rows': len(feature_keys - error_keys),
        'unmatched_error_rows': len(error_keys - feature_keys),
        'match_rate': float(len(matched_rows) / max(len(features), 1)),
    }
    fields = list(features[0].keys()) if features else KEY_FIELDS
    for field in ['baseline_ADE', 'baseline_FDE', 'high_error_label', 'high_error_threshold']:
        if field not in fields:
            fields.append(field)
    return matched_rows, fields, report, matched_keys


def compute_thresholds(rows):
    thresholds = {}
    for node_type in sorted({row.get('node_type') for row in rows}):
        values = [
            maybe_float(row.get('baseline_ADE'))
            for row in rows
            if row.get('node_type') == node_type and maybe_float(row.get('baseline_ADE')) is not None
        ]
        if values:
            thresholds[str(node_type)] = float(np.percentile(np.asarray(values, dtype=float), 75))
    return thresholds


def apply_labels(rows, thresholds):
    for row in rows:
        threshold = thresholds.get(str(row.get('node_type')))
        ade = maybe_float(row.get('baseline_ADE'))
        row['high_error_threshold'] = '' if threshold is None else threshold
        row['high_error_label'] = '' if threshold is None or ade is None else int(ade >= threshold)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', default=OUTPUT_DIR)
    parser.add_argument('--min_match_rate', type=float, default=0.95)
    args = parser.parse_args()

    output_dir = resolve(args.output_dir)
    split_payloads = {}
    alignment = {}
    for split in ['train', 'val']:
        rows, fields, report, _ = merge_split(output_dir, split)
        split_payloads[split] = {'rows': rows, 'fields': fields}
        alignment[split] = report

    thresholds = compute_thresholds(split_payloads['train']['rows'])
    for split, payload in split_payloads.items():
        rows = apply_labels(payload['rows'], thresholds)
        out = os.path.join(output_dir, f'semantic_rule_features_with_labels_{split}.csv')
        write_csv(out, rows, payload['fields'])
        alignment[split]['labeled_output_csv'] = out

    training_match_rate = alignment['train']['match_rate']
    alignment['can_train_calibrator'] = bool(training_match_rate >= args.min_match_rate)
    alignment['min_match_rate'] = args.min_match_rate
    alignment['blocking_reason'] = None if alignment['can_train_calibrator'] else (
        f'train match_rate {training_match_rate:.6f} < {args.min_match_rate:.6f}'
    )
    with open(os.path.join(output_dir, 'feature_error_alignment_report.json'), 'w', encoding='utf-8') as f:
        json.dump(alignment, f, indent=2, ensure_ascii=False)
    with open(os.path.join(output_dir, 'high_error_thresholds.json'), 'w', encoding='utf-8') as f:
        json.dump({'source_split': 'train', 'threshold_type': 'P75_baseline_ADE_by_node_type',
                   'thresholds': thresholds}, f, indent=2, ensure_ascii=False)
    print(json.dumps({'alignment': alignment, 'thresholds': thresholds}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
