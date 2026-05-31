import argparse
import csv
import json
import math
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


def maybe_float(value):
    try:
        if value in (None, '', 'NA'):
            return None
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def summarize(values):
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {'count': 0}
    return {
        'count': int(arr.size),
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'min': float(np.min(arr)),
        'p25': float(np.percentile(arr, 25)),
        'p50': float(np.percentile(arr, 50)),
        'p75': float(np.percentile(arr, 75)),
        'max': float(np.max(arr)),
    }


def corr(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)]
    if len(pairs) < 2:
        return None
    x = np.asarray([p[0] for p in pairs], dtype=float)
    y = np.asarray([p[1] for p in pairs], dtype=float)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', default=OUTPUT_DIR)
    args = parser.parse_args()

    output_dir = resolve(args.output_dir)
    payload = {'splits': {}}
    report_lines = ['# Semantic Calibrated Score Distribution Report', '']
    for split in ['train', 'val']:
        labeled = read_csv(os.path.join(output_dir, f'semantic_rule_features_with_labels_{split}.csv'))
        calibrated = read_csv(os.path.join(output_dir, f'calibrated_semantic_scores_{split}.csv'))
        cal_by_key = {key(row): row for row in calibrated}
        raw_scores = []
        cal_scores = []
        ades = []
        labels = []
        matched = 0
        for row in labeled:
            cal = cal_by_key.get(key(row))
            if cal is None:
                continue
            matched += 1
            raw_scores.append(maybe_float(row.get('semantic_score')))
            cal_scores.append(maybe_float(cal.get('semantic_score_calibrated')))
            ades.append(maybe_float(row.get('baseline_ADE')))
            labels.append(maybe_float(row.get('high_error_label')))
        split_payload = {
            'matched_rows': matched,
            'raw_semantic_score_distribution': summarize(raw_scores),
            'calibrated_semantic_score_distribution': summarize(cal_scores),
            'raw_semantic_vs_baseline_ADE_correlation': corr(raw_scores, ades),
            'calibrated_semantic_vs_baseline_ADE_correlation': corr(cal_scores, ades),
            'calibrated_semantic_vs_high_error_label_correlation': corr(cal_scores, labels),
        }
        payload['splits'][split] = split_payload
        report_lines.extend([
            f'## {split}',
            '```json',
            json.dumps(split_payload, indent=2, ensure_ascii=False),
            '```',
            '',
        ])
    json_path = os.path.join(output_dir, 'semantic_calibrated_score_distribution.json')
    md_path = os.path.join(output_dir, 'semantic_calibrated_score_distribution_report.md')
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
