import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np


DEFAULT_THRESHOLDS = [0.1, 0.2, 0.3, 0.5]


def _none_if_nan(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _read_risk_score_csv(path):
    scores = []
    semantic_fallback_values = []
    rows = []
    metadata_values = {
        'aqm_weight_source': set(),
        'risk_semantic_weight': set(),
        'risk_dynamic_weight': set(),
        'risk_proximity_weight': set(),
    }
    if not os.path.exists(path):
        return scores, semantic_fallback_values, rows, metadata_values
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            value = _none_if_nan(row.get('risk_score'))
            if value is None:
                continue
            scores.append(value)
            rows.append(row)
            semantic_fallback = _none_if_nan(row.get('semantic_risk_fallback_ratio'))
            if semantic_fallback is not None:
                semantic_fallback_values.append(semantic_fallback)
            if row.get('aqm_weight_source'):
                metadata_values['aqm_weight_source'].add(row.get('aqm_weight_source'))
            for field in ['risk_semantic_weight', 'risk_dynamic_weight', 'risk_proximity_weight']:
                value = _none_if_nan(row.get(field))
                if value is not None:
                    metadata_values[field].add(value)
    return scores, semantic_fallback_values, rows, metadata_values


def _read_aggregated_log(path):
    if not os.path.exists(path):
        return [], []
    scores = []
    semantic_fallback_values = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            mean_value = _none_if_nan(row.get('risk_score_mean'))
            if mean_value is not None:
                scores.append(mean_value)
            fallback = _none_if_nan(row.get('semantic_risk_fallback_ratio'))
            if fallback is not None:
                semantic_fallback_values.append(fallback)
    return scores, semantic_fallback_values


def _summary(scores, thresholds, source, semantic_fallback_values):
    payload = {
        'source': source,
        'num_scores': int(len(scores)),
        'risk_score_min': None,
        'risk_score_max': None,
        'risk_score_mean': None,
        'risk_score_std': None,
        'percentile_50': None,
        'percentile_75': None,
        'percentile_90': None,
        'percentile_95': None,
        'percentile_99': None,
        'semantic_risk_fallback_ratio': None,
        'semantic_fallback_note': None,
    }
    if semantic_fallback_values:
        payload['semantic_risk_fallback_ratio'] = float(np.mean(semantic_fallback_values))
        if payload['semantic_risk_fallback_ratio'] >= 1.0:
            payload['semantic_fallback_note'] = (
                'semantic map rule is fallback-only; current risk mainly reflects dynamic/proximity risk'
            )

    for threshold in thresholds:
        payload[f'high_risk_ratio_at_{threshold}'] = None

    if len(scores) == 0:
        payload['warning'] = 'no risk_score data found'
        return payload

    arr = np.asarray(scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        payload['warning'] = 'all risk_score values were non-finite'
        return payload

    payload.update({
        'num_scores': int(arr.size),
        'risk_score_min': float(np.min(arr)),
        'risk_score_max': float(np.max(arr)),
        'risk_score_mean': float(np.mean(arr)),
        'risk_score_std': float(np.std(arr)),
    })
    if source == 'aggregated_log_stats':
        payload['percentile_note'] = 'percentiles unavailable from epoch-level aggregate stats'
    else:
        for percentile in [50, 75, 90, 95, 99]:
            payload[f'percentile_{percentile}'] = float(np.percentile(arr, percentile))

    for threshold in thresholds:
        payload[f'high_risk_ratio_at_{threshold}'] = float(np.mean(arr > threshold))

    if payload.get('high_risk_ratio_at_0.5') == 0.0:
        payload['threshold_note'] = (
            'high_risk_ratio@0.5 is 0; consider using 0.1 or 0.2 for mini/debug analysis'
        )
    return payload


def _write_csv(path, payload, thresholds):
    fields = [
        'experiment_name',
        'aqm_weight_source',
        'risk_semantic_weight',
        'risk_dynamic_weight',
        'risk_proximity_weight',
        'source',
        'num_scores',
        'risk_score_min',
        'risk_score_max',
        'risk_score_mean',
        'risk_score_std',
        'percentile_50',
        'percentile_75',
        'percentile_90',
        'percentile_95',
        'percentile_99',
    ] + [f'high_risk_ratio_at_{threshold}' for threshold in thresholds] + [
        'semantic_risk_fallback_ratio',
        'semantic_fallback_note',
        'threshold_note',
        'warning',
    ]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow({field: payload.get(field) for field in fields})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', default='results')
    parser.add_argument('--experiment_name', default='full_dranet')
    parser.add_argument('--thresholds', nargs='*', type=float, default=DEFAULT_THRESHOLDS)
    parser.add_argument('--risk_semantic_weight', type=float, default=None)
    parser.add_argument('--risk_dynamic_weight', type=float, default=None)
    parser.add_argument('--risk_proximity_weight', type=float, default=None)
    args = parser.parse_args()

    experiment_dir = os.path.join(args.results_dir, args.experiment_name)
    risk_csv = os.path.join(experiment_dir, 'risk_scores_eval.csv')
    scores, fallback_values, _, metadata_values = _read_risk_score_csv(risk_csv)
    source = 'per_agent_eval'
    override_active = any(value is not None for value in [
        args.risk_semantic_weight,
        args.risk_dynamic_weight,
        args.risk_proximity_weight,
    ])
    expected_metadata = {
        'aqm_weight_source': 'cli_override_calibrated' if override_active else None,
        'risk_semantic_weight': args.risk_semantic_weight,
        'risk_dynamic_weight': args.risk_dynamic_weight,
        'risk_proximity_weight': args.risk_proximity_weight,
    }

    if len(scores) == 0:
        print(f'[Risk Distribution Warning] No per-agent eval risk scores found at {risk_csv}; falling back to train_log.csv.')
        scores, fallback_values = _read_aggregated_log(os.path.join(experiment_dir, 'train_log.csv'))
        source = 'aggregated_log_stats'

    payload = _summary(scores, args.thresholds, source, fallback_values)
    payload['experiment_name'] = args.experiment_name
    payload['risk_score_file'] = risk_csv if source == 'per_agent_eval' else None
    if source == 'per_agent_eval':
        for field in ['aqm_weight_source', 'risk_semantic_weight', 'risk_dynamic_weight', 'risk_proximity_weight']:
            values = metadata_values.get(field, set())
            if len(values) == 1:
                payload[field] = next(iter(values))
            elif len(values) > 1:
                payload[field] = sorted(values)
            else:
                payload[field] = None
        if override_active:
            stale_reasons = []
            for field, expected in expected_metadata.items():
                if expected is None:
                    continue
                observed = payload.get(field)
                if field == 'aqm_weight_source':
                    if observed != expected:
                        stale_reasons.append(f'{field}: expected {expected}, observed {observed}')
                else:
                    observed_float = _none_if_nan(observed)
                    if observed_float is None or abs(observed_float - float(expected)) > 1e-8:
                        stale_reasons.append(f'{field}: expected {expected}, observed {observed}')
            if stale_reasons:
                payload['warning'] = (
                    'risk_scores_eval.csv metadata does not match requested calibrated override; '
                    'rerun evaluate_high_risk_metrics.py with the same risk weights. '
                    + '; '.join(stale_reasons)
                )
    else:
        payload['aqm_weight_source'] = 'aggregated_log_stats'
        payload['risk_semantic_weight'] = args.risk_semantic_weight
        payload['risk_dynamic_weight'] = args.risk_dynamic_weight
        payload['risk_proximity_weight'] = args.risk_proximity_weight

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    Path(experiment_dir).mkdir(parents=True, exist_ok=True)
    json_path = os.path.join(experiment_dir, 'risk_distribution.json')
    csv_path = os.path.join(experiment_dir, 'risk_distribution.csv')
    legacy_json_path = os.path.join(args.results_dir, 'risk_distribution.json')
    legacy_csv_path = os.path.join(args.results_dir, 'risk_distribution.csv')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    _write_csv(csv_path, payload, args.thresholds)
    with open(legacy_json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    _write_csv(legacy_csv_path, payload, args.thresholds)

    print(f'Wrote risk distribution JSON: {json_path}')
    print(f'Wrote risk distribution CSV: {csv_path}')
    print(f'Wrote legacy risk distribution JSON: {legacy_json_path}')
    print(f'Wrote legacy risk distribution CSV: {legacy_csv_path}')
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
