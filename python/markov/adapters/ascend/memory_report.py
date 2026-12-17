"""Align external Linux and driver observations with each HTTP serving phase."""

from __future__ import annotations

from decimal import Decimal


SAMPLE_PERIOD_NS = 500_000_000


def _summary(readings: list, issues: list, method: str, requests: list) -> dict:
    result = {"method": method, "samples": len(readings), "dropped": len(issues), "issues": sorted(set(issues))}
    if not readings:
        if not issues:
            result["issues"].append("No sample fell entirely inside this phase")
        return dict(result, status="unavailable", peak_bytes=None)
    if len(readings) == 1:
        result["issues"].append("Only one sample in this phase")

    peak, row = max(readings, key=lambda reading: reading[0])
    requests_at_peak = [name for name, begin, end in requests if begin < row["end_ns"] and end > row["begin_ns"]]
    starts = [sample["monotonic_ns"] for _, sample in readings]
    decimated = {}
    for stride in (2, 4):
        if len(readings) >= stride:
            decimated[str(stride)] = min(max(v for v, _ in readings[i::stride]) for i in range(stride))

    return dict(
        result,
        status="partial" if issues or len(readings) == 1 else "completed",
        initial_bytes=readings[0][0],
        initial_at_ns=readings[0][1]["begin_ns"],
        peak_bytes=peak,
        peak_at_ns=(row["begin_ns"] + row["end_ns"]) // 2,
        peak_interval_ns=[row["begin_ns"], row["end_ns"]],
        peak_request=requests_at_peak[0] if len(requests_at_peak) == 1 else None,
        peak_overlapping_requests=requests_at_peak,
        max_sample_duration_ns=max(sample["duration_ns"] for _, sample in readings),
        max_start_interval_ns=max((b - a for a, b in zip(starts, starts[1:])), default=None),
        decimated_min_peak_bytes=decimated,
    )


def _device_series(rows: list[dict], device: int, idle: dict, loading: bool) -> tuple[list, list, str]:
    if "issue" in idle:
        return [], [idle["issue"]], "unavailable"
    valid, issues = [], []
    use_delta = False
    for row in rows:
        if "issue" in row:
            issues.append(row["issue"])
            continue
        card = row["cards"][str(device)]
        if "issue" in card:
            issues.append(card["issue"])
            continue
        owners = card["owners"]
        foreign = set(map(int, owners)) - set(row["pids"])
        if foreign or idle["owners"]:
            issues.append(f"NPU {device} has a process outside this service")
            continue
        if not owners and not loading:
            issues.append(f"NPU {device} has no visible service process")
            continue
        valid.append((card, row))
        if owners and (None in owners.values() or not sum(owners.values())):
            use_delta = True

    # Keep a single counter across the window. Only exclusive devices may use
    # the difference between total HBM and the pre-launch idle reading.
    readings = []
    for card, row in valid:
        value = card["hbm_bytes"] - idle["hbm_bytes"] if use_delta else sum(card["owners"].values())
        if value < 0:
            issues.append("HBM usage fell below the idle reading")
        else:
            readings.append((value, row))
    return readings, issues, "exclusive_hbm_delta" if use_delta else "service_process_memory"


def _phase(
    begin: int, end: int, observations: list, requests: list, devices: tuple, baseline: dict, loading=False
) -> dict:
    """Leave reads that straddle a phase boundary out of both adjacent summaries."""
    rows = [row for row in observations if begin <= row["begin_ns"] <= row["end_ns"] <= end]
    host = [row for row in rows if row["source"] == "host"]
    valid = [(row["pss_bytes"], row) for row in host if "issue" not in row]
    issues = [row["issue"] for row in host if "issue" in row]
    memory = _summary(valid, issues, "service_pss", requests)
    if valid:
        _, peak = max(valid, key=lambda reading: reading[0])
        memory.update(
            pids=peak["pids"],
            components_at_peak_bytes=peak["components_bytes"],
            container_at_peak_bytes=peak["container_bytes"],
            container_cache_at_peak_bytes=peak["container_cache_bytes"],
        )

    cards = []
    totals = {}
    device_rows = [row for row in rows if row["source"] == "device"]
    for logical, device in enumerate(devices):
        readings, issues, method = _device_series(device_rows, device, baseline[device], loading)
        card = _summary(readings, issues, method, requests)
        card.update(device=logical, physical_device=device, idle_hbm_bytes=baseline[device].get("hbm_bytes"))
        cards.append(card)
        for value, row in readings:
            totals.setdefault(row["monotonic_ns"], []).append(value)

    peaks = [card["peak_bytes"] for card in cards]
    return {
        "begin_ns": begin,
        "end_ns": end,
        "host": memory,
        "devices": cards,
        "max_device_peak_bytes": max(peaks) if None not in peaks else None,
        "concurrent_device_peak_bytes": max((sum(v) for v in totals.values() if len(v) == len(devices)), default=None),
    }


def memory_report(
    server: dict, requests: list, observations: list, devices: tuple, baseline: dict, issues: list
) -> dict:
    def ns(value: str) -> int:
        return int(Decimal(value) * 1_000_000)

    formal = [r for r in requests if r["kind"] == "request" and r["measure"]]
    if not formal or any(r["status"] != "ok" for r in formal):
        raise ValueError("No complete formal requests")
    windows = [(r["logical_request_id"], ns(r["start_time_ms"]), ns(r["end_time_ms"])) for r in formal]
    begin, end = windows[0][1], windows[-1][2]
    ready = server.get("ready_ns")
    stopping = server.get("stopping_ns")
    stopped = server.get("stopped_ns")
    if not (ready and stopping and stopped and server["launched_ns"] <= ready <= begin < end <= stopping <= stopped):
        raise ValueError("HTTP and server lifecycle clocks cannot be aligned")

    offsets = [row["begin_ns"] - row["monotonic_ns"] for row in observations]
    clock_span = max(offsets) - min(offsets)
    if clock_span > SAMPLE_PERIOD_NS or any(row["end_ns"] < row["begin_ns"] for row in observations):
        raise ValueError("Wall clock moved by more than one sample period or ran backwards")

    report = {
        "server": server,
        "samples_path": "memory_samples.jsonl",
        "min_sample_period_ns": SAMPLE_PERIOD_NS,
        "clock_offset_span_ns": clock_span,
        "issues": issues,
        "qualification": "Sampled peaks are lower bounds. Reported driver MB use 2^20 bytes. PSS excludes client and observer.",
    }
    for phase, start, finish in (
        ("startup", server["launched_ns"], ready),
        ("warmup", ready, begin),
        ("formal", begin, end),
        ("post_response", end, stopped),
    ):
        report[phase] = _phase(start, finish, observations, windows, devices, baseline, loading=phase == "startup")

    measured = report["formal"]
    states = {domain["status"] for domain in [measured["host"], *measured["devices"]]}
    report["status"] = states.pop() if len(states) == 1 and not issues else "partial"
    return report
