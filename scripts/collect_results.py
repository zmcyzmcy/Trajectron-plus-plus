import argparse
import csv
import json
import os
import re
from pathlib import Path


GENERAL_FIELDS = [
    'experiment_name',
    'source_file',
    'epoch',
    'best_epoch',
    'train_loss',
    'val_loss',
    'ADE',
    'FDE',
    'minADE',
    'minFDE',
    'NLL',
    'semantic_risk_enabled',
    'semantic_risk_fallback_ratio',
    'semantic_fallback_note',
]

HIGH_RISK_FIELDS = [
    'experiment_name',
    'source_file',
    'threshold',
    'high_risk_count',
    'high_risk_ratio',
    'HR_ADE',
    'HR_FDE',
    'HR_minADE',
    'HR_minFDE',
    'hr_metric_status',
    'risk_mask_source',
    'reason',
    'semantic_risk_fallback_ratio',
    'semantic_fallback_note',
]

ATTENTION_FIELDS = [
    'experiment_name',
    'source_file',
    'correlation_mode',
    'attention_risk_correlation',
    'attention_risk_correlation_median',
    'high_risk_attention_mean',
    'low_risk_attention_mean',
    'num_high_risk_edges',
    'num_low_risk_edges',
    'risk_bias_mean',
    'risk_bias_max',
    'attention_alpha_mean',
    'attention_alpha_max',
]


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def value(payload, *names):
    for name in names:
        if name in payload:
            return payload[name]
    return None


def experiment_name_from_path(path, payload):
    name = payload.get('experiment_name')
    if name:
        return name
    parent = os.path.basename(os.path.dirname(path))
    return parent if parent else None


def is_main_json(path):
    name = os.path.basename(path)
    return (
        name == 'best_eval.json'
        or re.match(r'eval_epoch_\d+\.json$', name) is not None
        or name in {'hr_eval.json', 'attention_analysis.json', 'risk_distribution.json'}
    )


def iter_main_json(results_dir):
    for root, _, files in os.walk(results_dir):
        for name in files:
            path = os.path.join(root, name)
            if name.endswith('.json') and is_main_json(path):
                yield path


def semantic_note(fallback):
    try:
        fallback = float(fallback)
    except (TypeError, ValueError):
        return None
    if fallback >= 1.0:
        return 'semantic map rule is fallback-only; current risk mainly reflects dynamic/proximity risk'
    return None


def add_general_row(rows, path, payload):
    experiment_name = experiment_name_from_path(path, payload)
    fallback = value(payload, 'semantic_risk_fallback_ratio')
    rows.append({
        'experiment_name': experiment_name,
        'source_file': os.path.relpath(path),
        'epoch': value(payload, 'epoch'),
        'best_epoch': value(payload, 'best_epoch', 'epoch'),
        'train_loss': value(payload, 'train_loss'),
        'val_loss': value(payload, 'val_loss'),
        'ADE': value(payload, 'ADE', 'ade'),
        'FDE': value(payload, 'FDE', 'fde'),
        'minADE': value(payload, 'minADE', 'minade'),
        'minFDE': value(payload, 'minFDE', 'minfde'),
        'NLL': value(payload, 'NLL', 'nll_loss', 'val_loss'),
        'semantic_risk_enabled': value(payload, 'semantic_risk_enabled'),
        'semantic_risk_fallback_ratio': fallback,
        'semantic_fallback_note': value(payload, 'semantic_fallback_note') or semantic_note(fallback),
    })


def add_high_risk_rows(rows, path, payload):
    experiment_name = experiment_name_from_path(path, payload)
    fallback = value(payload, 'semantic_risk_fallback_ratio')
    fallback_note = value(payload, 'semantic_fallback_note') or semantic_note(fallback)
    if 'thresholds' in payload and isinstance(payload['thresholds'], list):
        for item in payload['thresholds']:
            rows.append({
                'experiment_name': experiment_name,
                'source_file': os.path.relpath(path),
                'threshold': value(item, 'threshold'),
                'high_risk_count': value(item, 'high_risk_count'),
                'high_risk_ratio': value(item, 'high_risk_ratio'),
                'HR_ADE': value(item, 'HR_ADE'),
                'HR_FDE': value(item, 'HR_FDE'),
                'HR_minADE': value(item, 'HR_minADE'),
                'HR_minFDE': value(item, 'HR_minFDE'),
                'hr_metric_status': value(payload, 'hr_metric_status'),
                'risk_mask_source': value(payload, 'risk_mask_source'),
                'reason': value(item, 'reason') or value(payload, 'reason'),
                'semantic_risk_fallback_ratio': fallback,
                'semantic_fallback_note': fallback_note,
            })
        return

    for key, val in payload.items():
        if key.startswith('high_risk_ratio_at_'):
            threshold = key.replace('high_risk_ratio_at_', '')
            rows.append({
                'experiment_name': experiment_name,
                'source_file': os.path.relpath(path),
                'threshold': threshold,
                'high_risk_count': None,
                'high_risk_ratio': val,
                'HR_ADE': None,
                'HR_FDE': None,
                'HR_minADE': None,
                'HR_minFDE': None,
                'hr_metric_status': 'coverage_only',
                'risk_mask_source': value(payload, 'risk_mask_source'),
                'reason': 'risk distribution coverage only',
                'semantic_risk_fallback_ratio': fallback,
                'semantic_fallback_note': fallback_note,
            })


def add_attention_row(rows, path, payload):
    rows.append({
        'experiment_name': experiment_name_from_path(path, payload),
        'source_file': os.path.relpath(path),
        'correlation_mode': value(payload, 'correlation_mode'),
        'attention_risk_correlation': value(payload, 'attention_risk_correlation'),
        'attention_risk_correlation_median': value(payload, 'attention_risk_correlation_median'),
        'high_risk_attention_mean': value(payload, 'high_risk_attention_mean'),
        'low_risk_attention_mean': value(payload, 'low_risk_attention_mean'),
        'num_high_risk_edges': value(payload, 'num_high_risk_edges'),
        'num_low_risk_edges': value(payload, 'num_low_risk_edges'),
        'risk_bias_mean': value(payload, 'risk_bias_mean'),
        'risk_bias_max': value(payload, 'risk_bias_max'),
        'attention_alpha_mean': value(payload, 'attention_alpha_mean'),
        'attention_alpha_max': value(payload, 'attention_alpha_max'),
    })


def write_csv(path, fields, rows):
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, 'NA') if row.get(field) is not None else 'NA' for field in fields})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', default='results')
    args = parser.parse_args()

    general_rows = []
    high_risk_rows = []
    attention_rows = []
    experiments = set()

    for path in iter_main_json(args.results_dir):
        try:
            payload = load_json(path)
        except Exception as exc:  # noqa: BLE001
            print(f'[Collect Warning] skipping {path}: {exc}')
            continue
        name = os.path.basename(path)
        experiment_name = experiment_name_from_path(path, payload)
        if experiment_name:
            experiments.add(experiment_name)

        if name in {'best_eval.json'} or re.match(r'eval_epoch_\d+\.json$', name):
            add_general_row(general_rows, path, payload)
        elif name == 'hr_eval.json':
            add_high_risk_rows(high_risk_rows, path, payload)
            if any(value(payload, metric) is not None for metric in ['ADE', 'FDE', 'minADE', 'minFDE']):
                add_general_row(general_rows, path, payload)
        elif name == 'risk_distribution.json':
            add_high_risk_rows(high_risk_rows, path, payload)
        elif name == 'attention_analysis.json':
            add_attention_row(attention_rows, path, payload)

    write_csv(os.path.join(args.results_dir, 'summary_general.csv'), GENERAL_FIELDS, general_rows)
    write_csv(os.path.join(args.results_dir, 'summary_high_risk.csv'), HIGH_RISK_FIELDS, high_risk_rows)
    write_csv(os.path.join(args.results_dir, 'summary_attention.csv'), ATTENTION_FIELDS, attention_rows)
    print('Collected experiments: ' + ', '.join(sorted(experiments)))
    print(f'Wrote {len(general_rows)} general rows, {len(high_risk_rows)} high-risk rows, {len(attention_rows)} attention rows.')


if __name__ == '__main__':
    main()
