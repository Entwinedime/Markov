"""Recompute HTTP and memory error summaries from the evidence paths in a CSV."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

from compare import compare
from markov.artifacts.request import read_json


def scores(row):
    # Only the input paths and labels are needed, never the exported predictions or scores.
    prediction = read_json(Path(row["prediction_report"]))
    normal = json.loads(row["normal_observations"])
    observed = Path(row["observation"]) if "observation" in row else None
    pair = compare(prediction, row["target"], normal, observed)
    yield "http_sec", pair["timing"]["mean_sec"], pair["timing"]

    for item in pair.get("memory", []):
        domain = item["domain"]
        if domain.startswith("device_"):
            domain = "each_card"
        yield domain + "_bytes", item["observed_bytes"], item


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for metric, measured, result in scores(row):
            for line in (None, row["line"]):
                groups[row["panel"], line, metric].append((measured, result))

    for (panel, line, metric), items in groups.items():
        valid = [(m, r) for m, r in items if r["ape_percent"] is not None]
        errors = sorted(r["ape_percent"] for _, r in valid)
        actual = sum(m for m, _ in valid)
        absolute = sum(abs(r["delta"]) for _, r in valid)

        yield {
            "panel": panel,
            "line": line,
            "metric": metric,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cells", type=Path, help="One row per prediction. Include observation for memory scoring.")
    args = parser.parse_args()

    with args.cells.open(encoding="utf-8-sig", newline="") as source:
        results = list(summarize(csv.DictReader(source)))

    if results:
        writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
