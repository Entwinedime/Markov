"""Recompute error summaries from observations, split by source relationship and model."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

from compare import compare
from markov.artifacts.request import read_json


def scores(pair):
    timing = pair["timing"]
    yield "http_sec", timing["mean_sec"], timing

    for item in pair.get("memory", []):
        domain = item["domain"]
        if domain.startswith("device_"):
            domain = "each_card"
        yield domain + "_bytes", item["observed_bytes"], item


def distribution(items):
    valid = [(m, r) for m, r in items if r["ape_percent"] is not None]
    errors = sorted(r["ape_percent"] for _, r in valid)
    actual = sum(m for m, _ in valid)
    absolute = sum(abs(r["delta"]) for _, r in valid)

    return {
        "planned": len(items),
        "valid": len(valid),
        "under10": sum(e < 10 for e in errors),
        "at_most15": sum(e <= 15 for e in errors),
        "measured_sum": actual,
        "absolute_error_sum": absolute,
        "scored_wape_percent": 100 * absolute / actual if actual else None,
        "scored_p90_percent": errors[math.ceil(0.9 * len(errors)) - 1] if errors else None,
        "scored_max_percent": errors[-1] if errors else None,
    }


def summarize(pairs):
    groups = defaultdict(list)
    for role, model, pair in pairs:
        for metric, measured, result in scores(pair):
            for line in (None, model):
                groups[role, line, metric].append((measured, result))

    for (role, line, metric), items in groups.items():
        yield {"role": role, "line": line, "metric": metric, **distribution(items)}


def recompute(rows):
    # Read each result once for adjacent targets. Only paths and labels come
    # from the CSV. A missing measurement is never a zero-second response.
    previous = None
    for row in rows:
        normal = json.loads(row["normal_observations"] or "[]")
        if not normal:
            continue

        path = Path(row["prediction_report"])
        if path != previous:
            prediction = read_json(path)
            previous = path

        observed = Path(row["observation"]) if row.get("observation") else None
        yield row["role"], row["line"], compare(prediction, row["target"], normal, observed)


def write_rows(stream, rows):
    records = iter(rows)
    first = next(records, None)
    if first is not None:
        writer = csv.DictWriter(stream, fieldnames=first, lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cells", type=Path, help="One row per prediction. Include observation for memory scoring.")
    args = parser.parse_args()

    with args.cells.open(encoding="utf-8-sig", newline="") as source:
        write_rows(sys.stdout, summarize(recompute(csv.DictReader(source))))
