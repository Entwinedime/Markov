"""Compare complete HTTP times. Keep deployment evidence separate from the time optimum."""

from __future__ import annotations

from collections import Counter


PLACEMENT = ("cpu_threads", "numa_pools", "resident_experts_per_layer")


def _screen(row, limits, minimum_kv_tokens):
    resources = row["resource_reservation"]
    memory = row.get("memory", {})
    capacity = memory.get("basis", {}).get("full_token_capacity")
    peaks = {
        "host_peak_bytes": memory.get("host", {}).get("peak_bytes"),
        "max_device_peak_bytes": memory.get("max_device_peak_bytes"),
    }
    values = {**resources, **peaks}
    absent, exceeded = [], []
    for key, limit in limits.items():
        value = values.get(key)
        if type(value) not in (int, float):
            absent.append(key)
        elif value > limit:
            exceeded.append(f"{key} {value} > {limit:.15g}")

    if minimum_kv_tokens is not None:
        if capacity is None:
            absent.append("full_token_capacity")
        elif capacity < minimum_kv_tokens:
            exceeded.append(f"full_token_capacity {capacity} < {minimum_kv_tokens}")

    if "native_cpu_binding_checked" in resources:
        if not resources["native_cpu_binding_checked"]:
            absent.append(resources["binding_issue"])
        for key in ("host_peak_bytes", "max_device_peak_bytes"):
            if key not in limits and peaks[key] is None:
                absent.append(key)
        if capacity is None and minimum_kv_tokens is None:
            absent.append("full_token_capacity")

    if exceeded:
        row.update(status="resource_envelope_exceeded", issue=", ".join(exceeded))
    elif absent:
        row.update(status="resource_accounting_unavailable", issue="Missing resource evidence: " + ", ".join(absent))
    else:
        row["status"] = "ranked"


def _choice(rows, limit, tolerance, reference):
    ranked = [row for row in rows if row["status"] == "ranked"]
    minimum = min((row["predicted_sec"] for row in ranked), default=None)
    tied = [row for row in ranked if row["predicted_sec"] == minimum]
    near = [
        row for row in ranked if limit is not None and row["predicted_sec"] <= min(limit, minimum * (1 + tolerance))
    ]

    def priority(row):
        values = row["resource_reservation"]
        placement = tuple(values[key] for key in PLACEMENT if key in reference)
        changes = sum(values[key] != reference[key] for key in PLACEMENT if key in reference)
        return placement, changes, row["predicted_sec"]

    fastest = min(tied, key=priority)["name"] if tied else None
    selected = fastest if near else None
    return {
        "fastest": fastest,
        "tied_fastest": [row["name"] for row in tied],
        "selected": selected,
        "near_fastest": [row["name"] for row in near],
        "recommended": min(near, key=priority)["name"] if near else None,
        "ranked": len(ranked),
    }


def rank_time(policy, rows):
    baseline = next(row for row in rows if row["name"] == policy.baseline)
    reference = baseline["resource_reservation"]
    seconds = baseline["predicted_sec"]
    limit = policy.maximum_time_sec
    if policy.maximum_time_ratio is not None and seconds is not None:
        limit = seconds * policy.maximum_time_ratio

    for row in rows:
        if row["prediction_status"] == "predicted":
            _screen(row, policy.resource_limits, policy.minimum_kv_tokens)
            if seconds:
                row["reduction_vs_baseline"] = 1 - row["predicted_sec"] / seconds

    choice = _choice(rows, limit, policy.time_tolerance, reference)
    if all(key in reference for key in PLACEMENT):
        thread_only = [
            row for row in rows if all(row["resource_reservation"][key] == reference[key] for key in PLACEMENT[1:])
        ]
        choice["thread_only"] = _choice(thread_only, limit, policy.time_tolerance, reference)

    resolved = {"ranked", "resource_envelope_exceeded", "resource_infeasible"}
    return {
        **choice,
        "objective": "minimum_time",
        "status": "completed" if limit is not None and all(row["status"] in resolved for row in rows) else "incomplete",
        "baseline": policy.baseline,
        "maximum_time_sec": limit,
        "maximum_time_ratio": policy.maximum_time_ratio,
        "time_tolerance": policy.time_tolerance,
        "selection_status": "selected" if choice["selected"] else "no_ranked_candidate_meets_time_constraint",
        "expected": len(rows),
        "statuses": dict(Counter(row["status"] for row in rows)),
        "resource_limits": policy.resource_limits,
        "minimum_kv_tokens": policy.minimum_kv_tokens,
        "pricing": None,
        "candidates": rows,
        "qualification": (
            "Selection minimizes complete HTTP. Within the declared tolerance and time limit, prefer fewer "
            "threads, pools and resident slots, then fewer changes, lower time and input order. "
            "Service peaks and KV capacity are estimates. Verify startup, placement, routing and timing before deployment."
        ),
    }
