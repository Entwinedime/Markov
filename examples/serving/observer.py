"""Compare four real measure observations in off/on/on/off order, without running a service."""

import argparse
import json
from pathlib import Path

from markov.artifacts.request import read_json
from markov.workflow.evaluation import normal_statistics


def peak_variation(reports: list[dict]) -> dict:
    grouped = {}
    for report in reports:
        phase = report.get("formal")
        if not phase:
            continue
        grouped.setdefault("host", []).append(phase["host"])
        for device in phase["devices"]:
            grouped.setdefault(f"device_{device['physical_device']}", []).append(device)

    variation = {}
    for name, pair in grouped.items():
        row = {
            "methods": [m["method"] for m in pair],
            "samples": [m["samples"] for m in pair],
            "status": [m["status"] for m in pair],
            "peak_bytes": [m["peak_bytes"] for m in pair],
        }
        variation[name] = row
        if len(pair) != 2 or len(set(row["methods"])) != 1 or None in row["peak_bytes"]:
            row["issue"] = "Two comparable peaks are required"
            continue

        first, second = row["peak_bytes"]
        row["repeat_span_bytes"] = abs(first - second)
        row["max_thinning_loss_bytes"] = {
            stride: max(m["peak_bytes"] - m["decimated_min_peak_bytes"][stride] for m in pair)
            for stride in pair[0]["decimated_min_peak_bytes"].keys() & pair[1]["decimated_min_peak_bytes"].keys()
        }
    return variation


def compare(paths: list[Path]) -> dict:
    inputs = []
    observed = []
    if len(set(paths)) != 4:
        raise ValueError("Use four distinct normal observations")

    for path, expected in zip(paths, (False, True, True, False), strict=True):
        capture = read_json(path.parent / "capture_input.json")
        capture.pop("budget")
        if capture.pop("observe_memory", False) != expected:
            raise ValueError(f"Expected observe_memory={expected} for {path}")
        inputs.append(capture)
        if expected:
            observed.append(read_json(path.parent / "memory_observation.json"))

    if any(item != inputs[0] for item in inputs[1:]):
        raise ValueError("The four runs do not share a deployment, workload and server configuration")
    seconds = normal_statistics([str(path) for path in paths])["samples_sec"]
    first, on1, on2, last = seconds
    effect = (on1 + on2 - first - last) / 2
    spread = abs(last - first)

    return {
        "observations": [str(path) for path in paths],
        "formal_sec": seconds,
        "clean_spread_sec": spread,
        "on_minus_off_sec": effect,
        "exceeds_repeat_spread": abs(effect) > spread,
        "peak_noise": peak_variation(observed),
        "issues": [report.get("issues", []) for report in observed],
        "idle_drift_bytes": [report.get("idle_drift_bytes") for report in observed],
        "qualification": "Inspect drift and dropped samples separately. Observed peaks are lower bounds.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path, nargs=4, help="normal_observation.json paths")
    args = parser.parse_args()
    print(json.dumps(compare([path.resolve() for path in args.observations]), indent=2, sort_keys=True))
