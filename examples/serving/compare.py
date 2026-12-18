"""Score one target with clean HTTP runs and a separate service-memory observation."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean

from markov.artifacts.request import read_json
from markov.workflow.evaluation import normal_statistics


def difference(predicted, measured):
    if predicted is None or not measured:
        return {"delta": None, "ape_percent": None, "signed_error_percent": None}

    delta = predicted - measured
    signed = 100 * delta / measured
    return {"delta": delta, "ape_percent": abs(signed), "signed_error_percent": signed}


def effective_configuration(capture):
    # SGLang predicts effective server arguments. KT keeps the source configuration,
    # including the original host path for the expert weights.
    return capture["server"] if capture["deployment"]["framework"] == "sglang" else capture["configuration"]


def settings(configuration):
    # Null optional server arguments are omitted by some native launchers. The
    # file backend parses its options as JSON, so object order carries no meaning.
    result = {k: v for k, v in configuration.items() if v is not None}
    options = "hicache_storage_backend_extra_config"
    if isinstance(result.get(options), str) and result[options]:
        result[options] = json.loads(result[options])
    return result


def observe(path, cell, workload, memory):
    capture = read_json(path.parent / "capture_input.json")
    if (
        capture.get("observe_memory", False) != memory
        or capture["deployment"] != cell["deployment"]
        or capture["workload"] != workload
        or settings(effective_configuration(capture)) != settings(cell["configuration"])
    ):
        raise ValueError(f"Different deployment, workload, configuration or observer setting: {path}")

    observation = read_json(path)
    rows = read_json(path.parent / observation["workload_report"])["requests"]
    formal = [row for row in rows if row["kind"] == "request" and row["measure"]]
    ids = [row["logical_request_id"] for row in formal]
    expected = [row["request"] for row in cell["requests"] if row["formal"]]
    if (
        len(ids) != len(workload["requests"]) - workload["formal_begin_index"]
        or len(set(ids)) != len(ids)
        or ((expected or cell["status"] == "predicted") and ids != expected)
    ):
        raise ValueError(f"Expected all formal requests in prediction order: {path}")

    return {
        row["logical_request_id"]: float((Decimal(row["end_time_ms"]) - Decimal(row["start_time_ms"])) / 1000)
        for row in formal
    }


def memory_domains(memory, formal, ranks):
    predicted = {card["device"]: card for card in memory.get("devices", [])}
    observed = {card["device"]: card for card in formal.get("devices", [])}
    pairs = [("host", memory.get("host", {}), formal.get("host", {}))]
    for index in range(ranks):
        pairs.append((f"device_{index}", predicted.get(index, {}), observed.get(index, {})))

    # A maximum over ranks is valid only if every card was measured.
    methods = {card["method"] for card in observed.values()}
    all_ranks = set(range(ranks))
    covered = observed.keys() == all_ranks and len(observed) == len(formal.get("devices", []))
    complete = covered and len(methods) == 1 and all(card["status"] == "completed" for card in observed.values())
    pairs.append(
        (
            "max_device",
            {
                "peak_bytes": memory.get("max_device_peak_bytes") if predicted.keys() == all_ranks else None,
                "method": "service_process_memory",
            },
            {
                "peak_bytes": formal.get("max_device_peak_bytes") if complete else None,
                "status": "completed" if complete else "partial" if observed else "unavailable",
                "method": next(iter(methods)) if len(methods) == 1 else "mixed" if methods else None,
                "issues": [] if complete else ["Need complete observations with one counter for all devices"],
            },
        )
    )
    for name, estimate, actual in pairs:
        peak = estimate.get("peak_bytes")
        measured = actual.get("peak_bytes")
        status = actual.get("status", "unavailable")
        issues = [*actual.get("issues", []), *estimate.get("issues", [])]
        if not actual:
            issues.append(f"Missing formal observation for {name}")
        if peak is None and not estimate.get("issues"):
            issues.append(f"Missing peak estimate for {name}")
        same_counter = estimate.get("method") == actual.get("method")
        if peak is not None and measured is not None and not same_counter:
            issues.append("Predicted and observed peaks use different counters")
        scores = difference(peak, measured if same_counter and status == "completed" else None)
        yield {
            "domain": name,
            "physical_device": actual.get("physical_device"),
            "method": actual.get("method"),
            "predicted_method": estimate.get("method"),
            "status": status,
            "predicted_request": estimate.get("peak_request"),
            "observed_request": actual.get("peak_request"),
            "predicted_bytes": peak,
            "observed_bytes": measured,
            "issues": issues,
            **scores,
        }


def compare(prediction, target, normal, observed=None):
    cell = next(row for row in prediction["cells"] if row["name"] == target)
    workload = read_json(Path(prediction["manifest"]).parent / "capture_input.json")["workload"]
    return compare_cell(cell, workload, normal, observed)


def compare_cell(cell, workload, normal, observed=None):
    if any(rule["factor"] != 1 and rule["matched_nodes"] for rule in cell.get("node_scale", [])):
        raise ValueError("NodeScale changed operation costs. Use an unscaled prediction for accuracy scoring.")

    samples = list(dict.fromkeys(str(Path(path).resolve()) for path in normal))
    runs = [observe(Path(path), cell, workload, False) for path in samples]
    if not runs or any(list(run) != list(runs[0]) for run in runs[1:]):
        raise ValueError("Expected matching formal requests in all clean runs")

    timing = normal_statistics(samples)
    predicted = cell["formal_http_sec"]
    result = {
        "target": cell["name"],
        "prediction_status": cell["status"],
        "normal": samples,
        "timing": {**timing, "predicted_sec": predicted, **difference(predicted, timing["mean_sec"])},
        "requests": [],
    }
    by_id = {row["request"]: row for row in cell["requests"] if row["formal"]}
    for identity in runs[0]:
        seconds = [run[identity] for run in runs]
        estimate = by_id.get(identity, {}).get("http_sec")
        result["requests"].append(
            {
                "request": identity,
                "normal_sec": seconds,
                "predicted_sec": estimate,
                **difference(estimate, mean(seconds)),
            }
        )

    if observed:
        if list(observe(observed, cell, workload, True)) != list(runs[0]):
            raise ValueError("Expected matching formal requests in the memory observation")
        normal_statistics([str(observed)])
        path = observed.parent / "memory_observation.json"
        report = read_json(path) if path.is_file() else {}
        result["observed"] = str(observed)
        result["memory_issues"] = report.get("issues", [])
        if not report.get("formal"):
            result["memory_issues"].append(f"Missing formal memory observations in {path}")
        ranks = cell["deployment"]["tensor_parallel"]
        result["memory"] = list(memory_domains(cell.get("memory", {}), report.get("formal") or {}, ranks))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True, help="Prediction report.json")
    parser.add_argument("--target", required=True)
    parser.add_argument("--normal", type=Path, nargs="+", required=True, help="Clean normal_observation.json paths")
    parser.add_argument("--observed", type=Path, help="normal_observation.json with observe_memory enabled")
    args = parser.parse_args()
    scores = compare(read_json(args.prediction), args.target, args.normal, args.observed)
    print(json.dumps(scores, indent=2, ensure_ascii=False))
