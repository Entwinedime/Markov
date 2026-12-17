"""Compare original and current KT costs on held-out independent forward measurements."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path

from markov.adapters.ktransformers import measurements as kt
from markov.artifacts.performance import Measurement, encoded
from markov.artifacts.request import read_json
from markov.workflow.performance import evaluate_response, train_response


@dataclass
class Request:
    resource: tuple[int, int, int]
    input_ids: tuple[int, ...]
    forwards: list[Measurement]


def load(paths):
    requests, origins = [], set()
    conditions, recipes = None, {}
    for path in paths:
        meta = kt.metadata(path)
        origin = encoded(meta["capture_origin"])
        if origin in origins or read_json(path.parent / "capture_input.json").get("observe_memory"):
            raise ValueError(f"Use each independent timing capture once, with memory observation off: {path}")
        origins.add(origin)

        current = kt.context(meta, meta["deployment"])
        if conditions is not None and conditions != current:
            raise ValueError(f"Different KT measurement conditions: {path}")
        conditions = current
        recipes.update(kt.recipes(meta))

        # A serial fixed-length request has one Prefill and output_length - 1 Decode steps.
        facts = iter(kt.measurements(path, meta))
        for index, item in enumerate(read_json(path.parent / "config.json")["workload"]["requests"]):
            length = item["max_new_tokens"]
            steps = list(islice(facts, length))
            warmup = index < meta["formal_begin_index"]
            if len(steps) != length or any(
                step.warmup != warmup
                or step.features["context_tokens"] != len(item["input_ids"]) + i
                or step.operation != ("forward.decode" if i else "forward.prefill")
                for i, step in enumerate(steps)
            ):
                raise ValueError(f"Missing or unexpected forward at request {index} in {path}")
            if warmup:
                continue

            work = steps[0].features
            resource = (work["cpu_threads"], work["numa_pools"], work["resident_experts"])
            requests.append(Request(resource, tuple(item["input_ids"]), steps))
        if next(facts, None) is not None:
            raise ValueError(f"Extra forwards in {path}")

    return requests, recipes


def fit(training, recipes, original):
    samples = defaultdict(list)
    for request in training:
        for step in request.forwards:
            work = step.features
            if original:
                work = {k: v for k, v in work.items() if k != "cpu_expert_load_excess"}
            samples[step.operation, step.implementation, step.timing_scope].append((work, step.duration_ns))

    models = {}
    for kind, rows in samples.items():
        recipe = recipes[kind]
        if original:
            predictors = [
                "query_tokens",
                "attention_pairs",
                "cpu_pairs_per_thread",
                "active_cpu_experts_per_pool",
                "npu_token_expert_pairs",
                "active_npu_experts",
            ]
            recipe = {**recipe, "feature": predictors, "coverage_features": list(rows[0][0])}
        models[kind[0]] = train_response(kind, recipe, rows, [])
    return models


def compare(requests, recipes, split, original):
    groups = defaultdict(list)
    for request in requests:
        groups[getattr(request, split)].append(request)
    if len(groups) < 2:
        raise ValueError(f"Need at least two distinct groups for {split}")

    measured = defaultdict(int)
    absolute = defaultdict(int)
    outside = 0
    worst = 0
    for group, held in groups.items():
        training = (request for request in requests if getattr(request, split) != group)
        models = fit(training, recipes, original)
        for request in held:
            actual, predicted = defaultdict(int), defaultdict(int)
            unsupported = False
            for step in request.forwards:
                if step.operation not in models:
                    raise ValueError(f"Held-out {split} leaves no training examples of {step.operation}")
                model = models[step.operation]
                unsupported |= any(
                    k not in model["extrapolation_features"] and not lo <= step.features[k] <= hi
                    for k, (lo, hi) in model["ranges"].items()
                )
                estimate = int(evaluate_response(model["response"], step.features) + 0.5)
                for key in (step.operation, "combined"):
                    actual[key] += step.duration_ns
                    predicted[key] += estimate

            # Sum serial Decode steps before taking the request's absolute error.
            outside += unsupported
            for key, duration in actual.items():
                measured[key] += duration
                absolute[key] += abs(predicted[key] - duration)
            worst = max(worst, abs(predicted["combined"] / actual["combined"] - 1))

    return {
        "folds": len(groups),
        "outside_training_domain_requests": outside,
        "wape_pct": {key: 100 * absolute[key] / value for key, value in measured.items()},
        "worst_request_ape_pct": 100 * worst,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+", help="Independent region_measurements.json paths")
    args = parser.parse_args()
    requests, recipes = load(args.captures)
    report = {
        "captures": len(args.captures),
        "requests": len(requests),
        "forwards": sum(len(request.forwards) for request in requests),
        "scope": "Closed forwards only, including diagnostics outside training ranges. HTTP is not scored.",
    }
    for split in ("resource", "input_ids"):
        report[split] = {
            name: compare(requests, recipes, split, name == "original") for name in ("original", "current")
        }
    print(json.dumps(report, indent=2))
