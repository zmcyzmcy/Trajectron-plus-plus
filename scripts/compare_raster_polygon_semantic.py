import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def parse_float(value):
    try:
        if value in (None, ''):
            return None
        value = float(value)
        return value if np.isfinite(value) else None
    except Exception:
        return None


def corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if np.sum(mask) < 2:
        return None
    if np.std(a[mask]) == 0 or np.std(b[mask]) == 0:
        return None
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def classify_disagreement(raster, polygon):
    if raster is None or polygon is None:
        return 'unknown'
    if abs(raster - polygon) <= 0.05:
        return 'agreement'
    if raster < polygon:
        return 'possible_coordinate_mismatch_or_polygon_stricter'
    return 'expected_layer_definition_difference'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_csv', default='results/semantic_polygon_debug/polygon_semantic_risk_scores_eval.csv')
    parser.add_argument('--output_dir', default='results/semantic_polygon_debug')
    parser.add_argument('--output_json', default=None)
    parser.add_argument('--output_csv', default=None)
    args = parser.parse_args()

    input_csv = resolve(args.input_csv)
    output_dir = resolve(args.output_dir)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    rows = []
    raster_scores = []
    polygon_scores = []
    class_counts = {}
    if os.path.exists(input_csv):
        with open(input_csv, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                raster = parse_float(row.get('semantic_score_raster_v1'))
                polygon = parse_float(row.get('semantic_score_polygon_v2'))
                category = classify_disagreement(raster, polygon)
                class_counts[category] = class_counts.get(category, 0) + 1
                if raster is not None:
                    raster_scores.append(raster)
                if polygon is not None:
                    polygon_scores.append(polygon)
                row['disagreement_category'] = category
                row['score_abs_diff'] = None if raster is None or polygon is None else abs(raster - polygon)
                rows.append(row)

    raster_arr = np.asarray(raster_scores, dtype=float)
    polygon_arr = np.asarray(polygon_scores, dtype=float)
    abs_diffs = [
        float(row['score_abs_diff'])
        for row in rows
        if row.get('score_abs_diff') not in (None, '')
    ]
    payload = {
        'input_csv': input_csv,
        'raster_v1_definition': 'processed raster channel 0 = union(lane, road_segment, drivable_area)',
        'polygon_v2_definition': 'NuScenesMap pure drivable_area record_on_point',
        'interpretation_note': 'Disagreement is not automatically a bug because raster_v1 and polygon_v2 use different layer definitions.',
        'num_rows': len(rows),
        'raster_score_mean': float(np.mean(raster_arr)) if raster_arr.size else None,
        'polygon_score_mean': float(np.mean(polygon_arr)) if polygon_arr.size else None,
        'correlation': corr(raster_scores, polygon_scores),
        'disagreement_count': int(sum(1 for d in abs_diffs if d > 0.05)),
        'mean_abs_diff': float(np.mean(abs_diffs)) if abs_diffs else None,
        'max_abs_diff': float(np.max(abs_diffs)) if abs_diffs else None,
        'disagreement_category_count': class_counts,
        'raster_inside_polygon_outside_count': class_counts.get('possible_coordinate_mismatch_or_polygon_stricter', 0),
        'raster_outside_polygon_inside_count': class_counts.get('expected_layer_definition_difference', 0),
        'examples_of_disagreement': [
            row for row in rows
            if row.get('disagreement_category') != 'agreement'
        ][:20],
    }

    json_path = resolve(args.output_json) if args.output_json else os.path.join(output_dir, 'raster_polygon_consistency.json')
    csv_path = resolve(args.output_csv) if args.output_csv else os.path.join(output_dir, 'raster_polygon_consistency.csv')
    Path(os.path.dirname(json_path)).mkdir(parents=True, exist_ok=True)
    Path(os.path.dirname(csv_path)).mkdir(parents=True, exist_ok=True)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = list(rows[0].keys()) if rows else ['disagreement_category']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
