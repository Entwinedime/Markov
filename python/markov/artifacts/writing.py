"""Publish local JSON artifacts and export the same prediction facts to tables."""

import csv
from itertools import chain
import json
from pathlib import Path
import tempfile


def write_json(path: Path, value) -> None:
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".partial", delete=False
    )
    pending = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def prediction_fields(row: dict) -> dict:
    """Keep each peak and its qualification together in pool and panel exports."""
    memory = row.get("memory", {})
    devices = {card["device"]: card["peak_bytes"] for card in memory.get("devices", [])}
    path = row.get("bottlenecks", {})
    leading = next(iter(path.get("stages", [])), {})

    return {
        "status": row["status"],
        "issue": row.get("issue"),
        "cache_shortfall": row.get("cache_shortfall"),
        "cost_gaps": row.get("cost_gaps", []),
        "rank_rejected_copies": row.get("storage", {}).get("rank_rejected_copies"),
        "memory_status": memory.get("status"),
        "host_peak_bytes": memory.get("host", {}).get("peak_bytes"),
        "device_peaks_bytes": devices or None,
        "max_device_peak_bytes": memory.get("max_device_peak_bytes"),
        "memory_extrapolated": memory.get("extrapolated"),
        "memory_issues": memory.get("issues", []) + memory.get("extrapolation_reasons", []),
        "time_extrapolated_queries": row["coverage"].get("extrapolated", 0) if row.get("coverage") else None,
        "bottleneck_status": path.get("status"),
        "leading_stage": leading.get("operation"),
        "leading_scope": leading.get("timing_scope"),
        "leading_critical_ns": leading.get("critical_ns"),
        "unexplained_ns": path.get("unexplained_ns"),
        "longest_request": (path.get("longest") or {}).get("request_id"),
    }


def write_rows(stream, rows) -> None:
    records = iter(rows)
    first = next(records, None)
    if first is None:
        return

    # Arrays and objects must round-trip, including paths and missing values.
    writer = csv.DictWriter(stream, fieldnames=first, lineterminator="\n")
    writer.writeheader()
    for row in chain((first,), records):
        writer.writerow({
            key: json.dumps(value, ensure_ascii=False, allow_nan=False) if isinstance(value, (list, dict)) else value
            for key, value in row.items()
        })
