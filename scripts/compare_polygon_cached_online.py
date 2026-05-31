import argparse
import csv
import json
import os
from pathlib import Path


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def read_csv(path):
    with open(path, 'r', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def key(row):
    return (str(row.get('scene_id')), str(row.get('node_id')), str(row.get('node_type')))


def to_float(value):
    try:
        if value is None or value == '':
            return None
        return float(value)
    except Exception:
        return None


def to_str(value):
    if value in (None, '', 'None'):
        return None
    return str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--online_csv',
                        default='results/semantic_polygon_debug/polygon_semantic_risk_scores_eval_full.csv')
    parser.add_argument('--cached_csv',
                        default='results/semantic_polygon_debug/polygon_precompute_scores_val.csv')
    parser.add_argument('--output_json',
                        default='results/semantic_polygon_debug/polygon_cached_vs_online_consistency.json')
    parser.add_argument('--output_csv',
                        default='results/semantic_polygon_debug/polygon_cached_vs_online_consistency.csv')
    parser.add_argument('--score_tolerance', type=float, default=1e-6)
    args = parser.parse_args()

    online_rows = {key(row): row for row in read_csv(resolve(args.online_csv))}
    cached_rows = {key(row): row for row in read_csv(resolve(args.cached_csv))}
    all_keys = sorted(set(online_rows) | set(cached_rows))
    rows = []
    mismatch_examples = []
    score_mismatch = 0
    fallback_mismatch = 0
    missing_online = 0
    missing_cached = 0

    for item_key in all_keys:
        online = online_rows.get(item_key)
        cached = cached_rows.get(item_key)
        if online is None:
            missing_online += 1
        if cached is None:
            missing_cached += 1
        online_score = to_float(online.get('semantic_score_polygon_v2')) if online else None
        cached_score = to_float(cached.get('semantic_score_polygon_cached')) if cached else None
        online_fallback = to_str(online.get('fallback_reason')) if online else None
        cached_fallback = to_str(cached.get('fallback_reason')) if cached else None
        score_diff = None
        is_score_match = None
        if online_score is not None and cached_score is not None:
            score_diff = abs(online_score - cached_score)
            is_score_match = score_diff <= args.score_tolerance
            score_mismatch += int(not is_score_match)
        is_fallback_match = online_fallback == cached_fallback
        fallback_mismatch += int(not is_fallback_match)
        row = {
            'scene_id': item_key[0],
            'node_id': item_key[1],
            'node_type': item_key[2],
            'online_score': online_score,
            'cached_score': cached_score,
            'score_abs_diff': score_diff,
            'score_match': is_score_match,
            'online_fallback_reason': online_fallback,
            'cached_fallback_reason': cached_fallback,
            'fallback_match': is_fallback_match,
            'cached_valid_checked_count': cached.get('valid_checked_count') if cached else None,
            'cached_outside_drivable_count': cached.get('outside_drivable_count') if cached else None,
            'online_counts_available': False,
        }
        rows.append(row)
        if (is_score_match is False or not is_fallback_match) and len(mismatch_examples) < 20:
            mismatch_examples.append(row)

    matched_score_count = sum(1 for row in rows if row['score_match'] is True)
    comparable_score_count = sum(1 for row in rows if row['score_match'] is not None)
    payload = {
        'online_csv': resolve(args.online_csv),
        'cached_csv': resolve(args.cached_csv),
        'num_online_rows': len(online_rows),
        'num_cached_rows': len(cached_rows),
        'num_union_rows': len(all_keys),
        'missing_online_count': missing_online,
        'missing_cached_count': missing_cached,
        'comparable_score_count': comparable_score_count,
        'matched_score_count': matched_score_count,
        'score_mismatch_count': score_mismatch,
        'fallback_mismatch_count': fallback_mismatch,
        'cached_vs_online_polygon_debug_match': (
            missing_online == 0 and missing_cached == 0 and score_mismatch == 0
        ),
        'online_count_fields_available': False,
        'note': 'Existing online debug CSV does not include per-node checked/outside counts; consistency uses score and fallback reason.',
        'mismatch_examples': mismatch_examples,
    }

    output_json = resolve(args.output_json)
    output_csv = resolve(args.output_csv)
    Path(os.path.dirname(output_json)).mkdir(parents=True, exist_ok=True)
    Path(os.path.dirname(output_csv)).mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        fieldnames = list(rows[0].keys()) if rows else [
            'scene_id', 'node_id', 'node_type', 'online_score', 'cached_score']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
