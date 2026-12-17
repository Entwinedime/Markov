"""Compact independent serving samples and estimate the serial HTTP high-water marks."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable
from decimal import Decimal
import json
from pathlib import Path

from markov.artifacts.request import read_json


def _sampled_requests(directory: Path, formal: dict, ranks: int) -> tuple[list[dict], list[str]]:
    requests = [r for r in read_json(directory / "workload_report.json")["requests"] if r["kind"] == "request"]
    ends = [int(Decimal(r["end_time_ms"]) * 1_000_000) for r in requests]
    cards = formal["devices"]
    samples = []
    query = 0
    for request in requests:
        tokens = request["input_tokens"]
        cached = request["response"]["meta_info"].get("cached_tokens") or 0
        query = max(query, tokens - cached)
        samples.append(
            {
                "input_tokens": tokens,
                "cached_tokens": cached,
                "generated_tokens": request["generated_tokens"],
                "max_prefill_tokens": query,
                "host": None,
                "devices": [None] * ranks,
            }
        )

    # Keep only a concurrent observation per request and memory domain.
    # A slow read crossing a request boundary sees at most the later shape.
    hosts = {}
    common_pids = None
    workers = set()
    with (directory / "memory_samples.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if "issue" in row or row["begin_ns"] < formal["begin_ns"] or row["end_ns"] > formal["end_ns"]:
                continue
            index = bisect_left(ends, row["end_ns"])
            if row["source"] == "host":
                common_pids = set(row["pids"]) if common_pids is None else common_pids.intersection(row["pids"])
                if index not in hosts or row["pss_bytes"] > hosts[index]["pss_bytes"]:
                    hosts[index] = row
                continue

            for card in cards:
                if card["status"] != "completed" or card["method"] != "service_process_memory":
                    continue
                owners = row["cards"][str(card["physical_device"])]["owners"]
                current = samples[index]["devices"]
                device = card["device"]
                total = sum(owners.values())

                # One worker per card owns the weights. The launcher may
                # additionally hold a small context on the first card.
                rank = max(owners, key=owners.get)
                workers.add(int(rank))
                if current[device] is None or total > current[device]["peak_bytes"]:
                    current[device] = {"peak_bytes": total, "control_bytes": total - owners[rank]}

    # A dropped compiler-helper round supplies no observation. Retain the
    # complete rounds only when they still include the serving workers.
    issues = []
    host = formal["host"]
    if host["samples"] < 2:
        issues.append("Fewer than two complete calibration PSS readings")
    elif not common_pids or len(common_pids) < ranks or not workers.issubset(common_pids):
        issues.append("Missing persistent service workers in calibration PSS")
    else:
        if host["dropped"]:
            issues.append(f"Calibration PSS kept {host['samples']} complete rounds and discarded {host['dropped']}")
        for index, row in hosts.items():
            processes = row["pss_by_pid_bytes"]
            samples[index]["host"] = {
                "peak_bytes": row["pss_bytes"],
                "helper_bytes": sum(p["Pss"] for pid, p in processes.items() if int(pid) not in common_pids),
                "resident_file_bytes": sum(processes[str(pid)].get("Pss_File", 0) for pid in common_pids),
                "resident_anon_bytes": sum(processes[str(pid)].get("Pss_Anon", 0) for pid in common_pids),
            }

    formal_ids = [i for i, request in enumerate(requests) if request["measure"]]
    missing = [i for i in formal_ids if samples[i]["host"] is None]
    if missing:
        issues.append(f"No calibration PSS for request indices {missing}")
    for rank in range(ranks):
        missing = [i for i in formal_ids if samples[i]["devices"][rank] is None]
        if missing:
            issues.append(f"No service readings on device {rank} for request indices {missing}")
    return samples, issues


def memory_facts(directory: Path, memory_layout: Callable[[dict], dict]) -> dict:
    """Only the offline import may consult model headers and service measurements."""
    record = {}
    try:
        record = read_json(directory / "region_measurements.json")
        if record["status"] != "completed" or record["profiling"] or not record["kind"].startswith("independent_"):
            raise ValueError("Memory calibration needs a completed independent capture")

        observed = read_json(directory / "memory_observation.json")
        if "formal" not in observed:
            raise ValueError("; ".join(observed["issues"]) or "Formal memory observation unavailable")
        config = read_json(directory / "config.json")
        if config["deployment"] != record["deployment"]:
            raise ValueError("Serving and independent memory deployments differ")
        samples, issues = _sampled_requests(directory, observed["formal"], config["deployment"]["tensor_parallel"])
        if not any(row["host"] or any(row["devices"]) for row in samples):
            raise ValueError("; ".join(issues) or "No usable formal memory samples")

        runtime_path = directory / "memory_runtime.json"
        runtime = read_json(runtime_path) if runtime_path.is_file() else {}
        if not runtime or runtime.get("status") == "unavailable":
            issues.append(runtime.get("issue", "Resolved serving memory configuration unavailable"))
        elif not runtime.get("max_total_num_tokens") and runtime.get("internal_states"):
            usage = runtime["internal_states"][0].get("memory_usage") or {}
            runtime["max_total_num_tokens"] = usage.get("token_capacity")
        return {
            "source": record["capture_origin"],
            "deployment": config["deployment"],
            "configuration": config.get("configuration", record["configuration"]),
            "layout": memory_layout(config),
            "runtime": runtime,
            "samples": samples,
            "status": "partial" if issues else "completed",
            "issues": issues,
        }
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return {
            "source": record.get("capture_origin"),
            "deployment": record.get("deployment"),
            "status": "unavailable",
            "issues": [f"Independent memory evidence unavailable: {error}"],
        }


class MemoryEstimate:
    """Evaluate simultaneous allocations at each response without re-running the cache."""

    def __init__(self, cell: dict, evidence: list[dict]):
        self.requests = []
        self.issues = [issue for entry in evidence for issue in entry.get("issues", [])]
        self.evidence = [
            entry
            for entry in evidence
            if entry.get("deployment") == cell["deployment"] and entry["status"] != "unavailable"
        ]
        self.devices = [[] for _ in range(cell["deployment"]["tensor_parallel"])]
        self.host = []
        self.extrapolation = set()
        self.limitations = [
            "Formal serial HTTP only. Independent process samples can miss short peaks and do not certify startup capacity.",
            "Workspace follows the smallest observed prefill high-water mark covering the request. Larger shapes use the last observation.",
        ]
        self.basis = {}
        self.device_lower_bound = None
        self.host_lower_bound = None
        if cell["status"] != "predicted" or any(
            row.get("response_ns") is None or row.get("prefill_tokens") is None for row in cell["requests"]
        ):
            self.issues.append("Incomplete execution cannot establish a formal memory peak")
            return
        if not self.evidence:
            self.issues.append("No compatible independent memory calibration for this deployment")
            return
        if any(entry["layout"] != self.evidence[0]["layout"] for entry in self.evidence):
            self.issues.append("Calibration sources disagree on the deployed weight or KV layout")
            self.evidence = []
            return

        # Warmup affects retained allocations but is outside the scored window.
        largest = 0
        for request in cell["requests"]:
            largest = max(request["prefill_tokens"], largest)
            if request["formal"]:
                self.requests.append((request, largest))
        if not self.requests:
            self.issues.append("No complete formal requests")

    def working_set(self, points: dict[int, dict], tokens: int) -> dict:
        if tokens > max(points):
            self.extrapolation.add(f"Prefill exceeds the largest sampled shape of {max(points)} tokens")
            return points[max(points)]
        if tokens < min(points):
            self.extrapolation.add(f"Prefill below the smallest sampled shape of {min(points)} tokens")
        return points[min(size for size in points if size >= tokens)]

    @staticmethod
    def observe(points: dict[int, dict], size: int, components: dict) -> None:
        """Use one observed component vector at each shape, never independent maxima."""
        if size not in points or sum(components.values()) > sum(points[size].values()):
            points[size] = components

    def project_host(self, points: dict[int, dict]) -> None:
        if not points:
            self.issues.append("No complete independent host process group")
            return
        for request, size in self.requests:
            components = self.working_set(points, size).copy()
            # The execution, including its initial cache state, owns specialization.
            if request.get("new_preparation") is False:
                components["temporary_processes"] = 0
            self.host.append(components)

    def project_devices(self, observations: list[tuple[dict, int]], allocations: dict) -> None:
        self.device_lower_bound = sum(allocations.values())
        for rank, rows in enumerate(self.devices):
            points = {}
            for entry, reserved in observations:
                for sample in entry["samples"]:
                    card = sample["devices"][rank]
                    if card is None:
                        continue
                    runtime = card["peak_bytes"] - reserved - card["control_bytes"]
                    if runtime < 0:
                        self.issues.append(f"Device {rank} process counters below declared allocation")
                        continue
                    components = {"control_processes": card["control_bytes"], "runtime_and_workspace": runtime}
                    self.observe(points, sample["max_prefill_tokens"], components)
            if not points:
                self.issues.append(f"No compatible device {rank} service samples")
                continue
            for _, size in self.requests:
                rows.append({**allocations, **self.working_set(points, size)})

    def _peak(self, rows: list[dict], minimum: int | None, label: str) -> dict:
        if not rows:
            return {
                "status": "unavailable",
                "peak_bytes": None,
                "peak_request": None,
                "components_at_peak_bytes": {},
                "known_allocation_bytes": minimum,
                "issues": self.issues or [f"No usable {label} samples"],
            }
        totals = [sum(row.values()) for row in rows]
        index = totals.index(max(totals))
        request = self.requests[index][0]
        return {
            "status": "predicted",
            "peak_bytes": totals[index],
            "peak_request": request["request"],
            "peak_request_interval_ns": [request["start_ns"], request["response_ns"]],
            "components_at_peak_bytes": rows[index],
            "previous_bytes": totals[index - 1] if index else None,
            "next_bytes": totals[index + 1] if index + 1 < len(rows) else None,
            "issues": [],
        }

    def report(self) -> dict:
        host = self._peak(self.host, self.host_lower_bound, "service PSS")
        host["method"] = "service_pss"
        devices = [
            dict(
                self._peak(rows, self.device_lower_bound, f"device {device}"),
                device=device,
                method="service_process_memory",
            )
            for device, rows in enumerate(self.devices)
        ]
        totals = [card["peak_bytes"] for card in devices]
        states = {entry["status"] for entry in [host, *devices]}
        return {
            "status": states.pop() if len(states) == 1 else "partial",
            "host": host,
            "devices": devices,
            "max_device_peak_bytes": max(totals) if None not in totals else None,
            "sources": [entry["source"] for entry in self.evidence],
            "basis": self.basis,
            "limitations": self.limitations,
            "extrapolated": bool(self.extrapolation),
            "extrapolation_reasons": sorted(self.extrapolation),
            "issues": list(dict.fromkeys(self.issues)),
        }
