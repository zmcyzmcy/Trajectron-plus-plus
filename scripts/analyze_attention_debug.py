import argparse
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch


def flatten_tensor_list(values):
    tensors = []
    for value in values or []:
        if isinstance(value, torch.Tensor):
            flat = value.detach().cpu().float().reshape(-1)
            if flat.numel() > 0:
                tensors.append(flat)
    if not tensors:
        return None
    return torch.cat(tensors, dim=0).numpy()


def safe_float(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def correlation(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def group_correlations(payload):
    attention = payload.get('attention_weights', [])
    source_risk = payload.get('source_risk_score', [])

    if any(key in payload for key in ['target_index', 'target_node_id', 'dst', 'edge_index']):
        mode = 'per_target'
    elif 'batch_index' in payload:
        mode = 'batch_grouped'
    else:
        mode = 'global_flatten'

    correlations = []
    if mode in ['per_target', 'batch_grouped'] and len(attention) == len(source_risk):
        for alpha, risk in zip(attention, source_risk):
            if not isinstance(alpha, torch.Tensor) or not isinstance(risk, torch.Tensor):
                continue
            alpha_np = alpha.detach().cpu().float().reshape(-1).numpy()
            risk_np = risk.detach().cpu().float().reshape(-1).numpy()
            if alpha_np.size != risk_np.size:
                continue
            corr = correlation(risk_np, alpha_np)
            if corr is not None:
                correlations.append(corr)
    else:
        alpha_np = flatten_tensor_list(attention)
        risk_np = flatten_tensor_list(source_risk)
        if alpha_np is not None and risk_np is not None and alpha_np.size == risk_np.size:
            corr = correlation(risk_np, alpha_np)
            if corr is not None:
                correlations.append(corr)

    return mode, correlations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', default=os.path.join('results', 'full_dranet', 'attention_debug'))
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--threshold', type=float, default=0.2)
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir or os.path.dirname(input_dir)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(os.path.join(input_dir, '*.pt')))
    all_alpha = []
    all_risk = []
    all_bias = []
    correlations = []
    modes = set()
    skipped = 0

    for path in files:
        try:
            payload = torch.load(path, map_location='cpu', weights_only=False)
        except Exception as exc:  # noqa: BLE001
            print(f'[Attention Analysis Warning] failed to load {path}: {exc}')
            skipped += 1
            continue

        alpha = flatten_tensor_list(payload.get('attention_weights', []))
        risk = flatten_tensor_list(payload.get('source_risk_score', []))
        bias = flatten_tensor_list(payload.get('risk_bias', []))
        if alpha is None or risk is None or alpha.size != risk.size:
            skipped += 1
            continue
        all_alpha.append(alpha)
        all_risk.append(risk)
        if bias is not None:
            all_bias.append(bias)
        mode, file_corrs = group_correlations(payload)
        modes.add(mode)
        correlations.extend(file_corrs)

    alpha = np.concatenate(all_alpha) if all_alpha else np.asarray([], dtype=float)
    risk = np.concatenate(all_risk) if all_risk else np.asarray([], dtype=float)
    bias = np.concatenate(all_bias) if all_bias else np.asarray([], dtype=float)

    if 'per_target' in modes:
        correlation_mode = 'per_target'
    elif 'batch_grouped' in modes:
        correlation_mode = 'batch_grouped'
    elif 'global_flatten' in modes:
        correlation_mode = 'global_flatten'
    else:
        correlation_mode = 'unavailable'

    high_mask = risk > args.threshold if risk.size else np.asarray([], dtype=bool)
    low_mask = ~high_mask if risk.size else np.asarray([], dtype=bool)
    result = {
        'num_files': len(files),
        'skipped_count': skipped,
        'num_edges': int(alpha.size),
        'correlation_mode': correlation_mode,
        'attention_risk_correlation': safe_float(np.mean(correlations)) if correlations else None,
        'attention_risk_correlation_median': safe_float(np.median(correlations)) if correlations else None,
        'attention_alpha_mean': safe_float(np.mean(alpha)) if alpha.size else None,
        'attention_alpha_max': safe_float(np.max(alpha)) if alpha.size else None,
        'attention_alpha_std': safe_float(np.std(alpha)) if alpha.size else None,
        'risk_bias_mean': safe_float(np.mean(bias)) if bias.size else None,
        'risk_bias_max': safe_float(np.max(bias)) if bias.size else None,
        'source_risk_score_mean': safe_float(np.mean(risk)) if risk.size else None,
        'source_risk_score_max': safe_float(np.max(risk)) if risk.size else None,
        'risk_threshold': args.threshold,
        'num_high_risk_edges': int(np.sum(high_mask)) if risk.size else 0,
        'num_low_risk_edges': int(np.sum(low_mask)) if risk.size else 0,
        'high_risk_attention_mean': safe_float(np.mean(alpha[high_mask])) if np.any(high_mask) else None,
        'low_risk_attention_mean': safe_float(np.mean(alpha[low_mask])) if np.any(low_mask) else None,
    }

    json_path = os.path.join(output_dir, 'attention_analysis.json')
    csv_path = os.path.join(output_dir, 'attention_analysis.csv')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(result.keys()))
        writer.writeheader()
        writer.writerow(result)

    print(f'Wrote attention analysis JSON: {json_path}')
    print(f'Wrote attention analysis CSV: {csv_path}')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
