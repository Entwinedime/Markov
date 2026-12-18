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
from markov.artifacts.writing import write_rows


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


def add_contrasts(rows):
    """Decompose the error only when the base itself has a matching clean run."""
    def source(row):
        return row["manifest"], row["initial"], row["source_environment"], row["performance"]

    anchors = {
        source(row): row
        for row in rows
        if row["role"] == "self"
        and row["environment"] == row["source_environment"]
        and row["delta"] is not None
    }
    for row in rows:
        base = anchors.get(source(row))
        row.update(base_bias_sec=None, predicted_change_sec=None, observed_change_sec=None, change_bias_sec=None)
        row["intervals_overlap"] = None
        if not base or row["delta"] is None:
            continue

        predicted = row["predicted_sec"] - base["predicted_sec"]
        measured = row["mean_sec"] - base["mean_sec"]
        row.update(
            base_bias_sec=base["delta"],
            predicted_change_sec=predicted,
            observed_change_sec=measured,
            change_bias_sec=predicted - measured,
        )
        if min(row["n"], base["n"]) >= 2:
            row["intervals_overlap"] = max(row["minimum_sec"], base["minimum_sec"]) <= min(
                row["maximum_sec"], base["maximum_sec"]
            )


def by_target(rows):
    """One vote per observed condition, even when several bases use it."""
    groups = defaultdict(list)
    for row in rows:
        if row["n"]:
            groups[row["scenario"]].append(row)
    for scene, group in groups.items():
        runs = {frozenset(row["normal_observations"]) for row in group}
        if len(runs) != 1:
            raise ValueError(f"Predictions for {scene} must share all clean repeats")

        valid = [row for row in group if row["ape_percent"] is not None]
        worst = max(valid, key=lambda row: row["ape_percent"], default=None)
        yield {
            "scenario": scene,
            "line": group[0]["line"],
            "workload": group[0]["workload"],
            "sources": len(group),
            "scored": len(valid),
            "repeats": group[0]["n"],
            "mean_sec": group[0]["mean_sec"],
            "mean_ape_percent": sum(row["ape_percent"] for row in valid) / len(valid) if valid else None,
            "worst_ape_percent": worst["ape_percent"] if worst else None,
            "worst_source": worst["manifest"] if worst else None,
        }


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cells", type=Path, help="One row per prediction. Include observation for memory scoring.")
    args = parser.parse_args()

    with args.cells.open(encoding="utf-8-sig", newline="") as source:
        write_rows(sys.stdout, summarize(recompute(csv.DictReader(source))))
