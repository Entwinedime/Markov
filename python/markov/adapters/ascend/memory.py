"""Keep the preflight capacity check separate from sampled serving memory."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import threading
import time

from markov.adapters.ascend.capture import DRIVER_TIMEOUT_SEC, AscendDevices, device_cards
from markov.adapters.ascend.memory_report import SAMPLE_PERIOD_NS, memory_report
from markov.artifacts.request import read_json
from markov.artifacts.writing import write_json
from markov.instrumentation.containers import container_state


def device_memory(participants: int) -> list[dict[str, int]]:
    """Use a child process to release preflight contexts before the service starts."""
    source = """
import json
import sys
import torch
import torch_npu

rows = []
for device in range(int(sys.argv[1])):
    free, total = torch.npu.mem_get_info(device)
    rows.append({'device': device, 'free_bytes': free, 'total_bytes': total})

print(json.dumps(rows))
"""
    result = subprocess.check_output([sys.executable, "-c", source, str(participants)], text=True, timeout=90)
    return json.loads(result.splitlines()[-1])


class _Service:
    """Identify the server's own session and descendants within this Docker cgroup."""

    def __init__(self, output: Path, server_pid: int):
        state = container_state(output / "container.id")
        if not state or not state["Running"]:
            raise ValueError("Inference container not running during memory observation")

        self.server_pid = server_pid
        cgroups = Path(f"/proc/{state['Pid']}/cgroup").read_text().splitlines()
        hierarchy = {line.split(":")[1]: line.split(":", 2)[2] for line in cgroups}
        if hierarchy.get("memory", "/") != "/":
            self.group = Path("/sys/fs/cgroup/memory") / hierarchy["memory"].lstrip("/")
            self.usage, self.cache = "memory.usage_in_bytes", "cache"
        elif hierarchy.get("", "/") != "/":
            self.group = Path("/sys/fs/cgroup") / hierarchy[""].lstrip("/")
            self.usage, self.cache = "memory.current", "file"
        else:
            raise ValueError("A dedicated container memory cgroup is unavailable")

    def pids(self) -> list[int]:
        parents = {}
        leader = None
        for pid in map(int, (self.group / "cgroup.procs").read_text().split()):
            try:
                text = Path(f"/proc/{pid}/status").read_text()
                session = os.getsid(pid)
            except (FileNotFoundError, ProcessLookupError):
                continue
            fields = dict(re.findall(r"^(State|PPid|NSpid):\s*(.+)$", text, re.M))
            if len(fields) != 3:
                raise ValueError(f"Missing PID namespace metadata for {pid}")
            if fields["State"].startswith("Z"):
                continue
            parents[pid] = int(fields["PPid"]), session
            if int(fields["NSpid"].split()[-1]) == self.server_pid:
                leader = pid

        # The server starts a new session. getsid reads host IDs even if /proc
        # omits the optional NSsid entry.
        members = {pid for pid, (_, session) in parents.items() if session == leader}
        if leader not in members:
            raise ValueError("No live inference server session")

        # Some workers create a new session after spawning.
        while children := {pid for pid, (parent, _) in parents.items() if parent in members} - members:
            members.update(children)
        return sorted(members)

    def host(self) -> dict:
        pids = self.pids()
        by_process = {}
        deadline = None

        # Compiler helpers can arrive in waves. Reconcile newly live PIDs within
        # this round only, without re-reading the large workers' page tables.
        while True:
            for pid in pids:
                if pid in by_process:
                    continue
                try:
                    rollup = Path(f"/proc/{pid}/smaps_rollup").read_text()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                fields = {
                    key: int(value) * 1024
                    for key, value in re.findall(
                        r"^(Pss|Pss_Anon|Pss_File|Pss_Shmem|Pss_Dirty):\s+(\d+) kB$", rollup, re.M
                    )
                }
                if "Pss" in fields:
                    by_process[pid] = fields

            pids = self.pids()
            if all(pid in by_process for pid in pids):
                break
            # Walking all TP workers may itself take longer than a period.
            # Start the bounded helper retry only after that first pass.
            if deadline is None:
                deadline = time.monotonic_ns() + SAMPLE_PERIOD_NS
            elif time.monotonic_ns() >= deadline:
                raise ValueError("Missing PSS for a live service process")

        # Pss_Dirty overlaps the anonymous, file and shared categories.
        totals = {}
        for pid in pids:
            for key, value in by_process[pid].items():
                if key != "Pss_Dirty":
                    totals[key] = totals.get(key, 0) + value

        # The container also includes the client and charged cache. Do not add it to PSS.
        stats = dict(line.split() for line in (self.group / "memory.stat").read_text().splitlines())
        return {
            "pids": pids,
            "pss_by_pid_bytes": {pid: by_process[pid] for pid in pids},
            "pss_bytes": totals.pop("Pss"),
            "components_bytes": totals,
            "container_bytes": int((self.group / self.usage).read_text()),
            "container_cache_bytes": int(stats[self.cache]),
        }


class MemoryObserver:
    """Sample on the host without attaching a runtime context to the inference devices."""

    def __init__(self, output: Path, runtime: AscendDevices):
        self.output = output
        self.runtime = runtime
        self.server = output / "memory_server.json"
        self.samples = output / "memory_samples.jsonl"
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.issues = []

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        while not self.server.exists():
            if self.stop.wait(0.1):
                return
        try:
            self.service = _Service(self.output, read_json(self.server)["pid"])
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.issues.append(str(error))
            return

        host = threading.Thread(target=self._sample, args=("host",), daemon=True)
        host.start()
        self._sample("device")
        host.join()

    def _sample(self, source: str) -> None:
        durations = deque(maxlen=3)
        while not self.stop.is_set():
            start = time.monotonic_ns()
            row = {"source": source, "monotonic_ns": start, "begin_ns": time.time_ns()}
            try:
                if "stopping_ns" in read_json(self.server):
                    return
                if source == "host":
                    row.update(self.service.host())
                else:
                    text = self.runtime.snapshot()
                    row["pids"] = self.service.pids()
                    row["cards"] = device_cards(text, self.runtime.devices)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                row["issue"] = str(error)
            row["end_ns"] = time.time_ns()
            row["duration_ns"] = time.monotonic_ns() - start
            try:
                with self.samples.open("a") as stream:
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            except OSError as error:
                self.issues.append(str(error))
                return

            # Throttle consistently expensive reads. One blocked warmup scan
            # must not postpone observation of the entire formal workload.
            elapsed = row["duration_ns"] / 1e9
            durations.append(elapsed)
            self.stop.wait(max(SAMPLE_PERIOD_NS / 1e9 - elapsed, 3 * median(durations)))

    def finish(self, deadline: float) -> str | None:
        if self.thread.ident is None:
            return None
        deadline = min(deadline, time.monotonic() + DRIVER_TIMEOUT_SEC)
        self.stop.set()
        self.thread.join()
        try:
            if not self.samples.exists():
                raise ValueError("No memory samples for this service")
            server = read_json(self.server)
            requests = read_json(self.output / "workload_report.json")["requests"]
            baseline = device_cards((self.output / "device_before.txt").read_text(), self.runtime.devices)
            with self.samples.open() as stream:
                observations = [json.loads(line) for line in stream]
            report = memory_report(server, requests, observations, self.runtime.devices, baseline, self.issues)
        except (OSError, ValueError) as error:
            report = {"status": "unavailable", "issues": [*self.issues, str(error)]}
        else:
            try:
                snapshot = self.runtime.wait_idle(deadline, after_shutdown=True)
                after = device_cards(snapshot, self.runtime.devices)
                report["idle_drift_bytes"] = {
                    device: card["hbm_bytes"] - baseline[device]["hbm_bytes"]
                    if "issue" not in card and "issue" not in baseline[device] and not card["owners"]
                    else None
                    for device, card in after.items()
                }
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                report["idle_drift_bytes"] = {device: None for device in self.runtime.devices}
                report["issues"].append(f"Post-shutdown idle drift unavailable: {error}")
        try:
            write_json(self.output / "memory_observation.json", report)
        except OSError as error:
            return str(error)
        return None
