"""Own Ascend device visibility and the native driver boundary."""

from __future__ import annotations

import json
import re
import subprocess
import time


MAX_IDLE_POLL_SEC = 15.0
DRIVER_TIMEOUT_SEC = 20
MIB = 1 << 20


def _timeout(deadline_sec: float) -> float:
    remaining = deadline_sec - time.monotonic()
    if remaining <= 0:
        raise ValueError("Timed out waiting for idle Ascend devices and stable HBM readings")
    return min(DRIVER_TIMEOUT_SEC, remaining)


def device_cards(snapshot: str, devices: tuple[int, ...]) -> dict[int, dict]:
    """Parse the host driver's single-chip Ascend table. Both memory columns count MiB."""
    if "HBM-Usage(MB)" not in snapshot or "Process memory(MB)" not in snapshot:
        return {device: {"issue": "Missing npu-smi HBM or process memory columns"} for device in devices}

    cards = {}
    device = None

    # Process continuation rows can omit the card/chip identifiers.
    owner_device = None
    for line in snapshot.splitlines():
        cells = [field.strip() for field in line.split("|")[1:-1]]
        if not cells:
            continue
        if len(cells) == 3:
            if match := re.match(r"^(\d+)\s+\S+", cells[0]):
                device = int(match[1])
            elif device in devices and (used := re.search(r"(\d+)\s*/\s*(\d+)$", cells[2])):
                if device in cards or cells[0] != "0":
                    cards[device] = {"issue": f"Expected one chip on physical NPU {device}"}
                else:
                    cards[device] = {"hbm_bytes": int(used[1]) * MIB, "capacity_bytes": int(used[2]) * MIB}
        elif len(cells) == 1 and (idle := re.match(r"No running processes found in NPU (\d+)", cells[0])):
            owner_device = None
            if int(idle[1]) in cards:
                cards[int(idle[1])]["owners"] = {}
        elif len(cells) == 4:
            if cells[0]:
                owner = re.match(r"^(\d+)\s+0$", cells[0])
                owner_device = int(owner[1]) if owner else None
            if owner_device in cards:
                if not cells[1].isdigit():
                    cards[owner_device]["issue"] = f"Unidentified process on physical NPU {owner_device}"
                    continue
                owners = cards[owner_device].setdefault("owners", {})
                owners[int(cells[1])] = int(cells[3]) * MIB if cells[3].isdigit() else None

    for device in devices:
        if not {"owners", "issue"}.intersection(cards.get(device, {})):
            cards[device] = {"issue": f"Incomplete npu-smi readings on physical NPU {device}"}
    return cards


class AscendDevices:
    def __init__(self, devices: tuple[int, ...]):
        self.devices = devices

    def snapshot(self, deadline_sec: float | None = None) -> str:
        timeout = DRIVER_TIMEOUT_SEC if deadline_sec is None else _timeout(deadline_sec)
        return subprocess.check_output(["npu-smi", "info"], text=True, timeout=timeout)

    def has_container_owner(self, deadline_sec: float) -> bool:
        containers = subprocess.check_output(["docker", "ps", "-q"], text=True, timeout=_timeout(deadline_sec)).split()
        if not containers:
            return False

        # A loading service owns its devices before the driver lists a process.
        result = subprocess.run(
            ["docker", "inspect", *containers], text=True, capture_output=True, timeout=_timeout(deadline_sec)
        )
        for container in json.loads(result.stdout):
            if not container["State"]["Running"] or container["HostConfig"]["Runtime"] != "ascend":
                continue
            environment = dict(value.split("=", 1) for value in container["Config"]["Env"] or ())
            for key in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
                visible = environment.get(key, "").split(",")
                if "all" in visible or any(str(device) in visible for device in self.devices):
                    return True
        return False

    def wait_idle(self, deadline_sec: float, *, after_shutdown: bool = False) -> str:
        delay_sec = 1.0
        previous = {}
        while True:
            state = self.snapshot(deadline_sec)
            free = all(re.search(rf"No running processes found in NPU {device}\b", state) for device in self.devices)

            # Driver accounting can outlive a PID. Require two idle readings
            # within one display unit wherever the driver exposes HBM.
            if free and not self.has_container_owner(deadline_sec):
                cards = device_cards(state, self.devices)
                current = {i: c["hbm_bytes"] for i, c in cards.items() if "issue" not in c}
                if current.keys() == previous.keys() and all(abs(v - previous[i]) <= MIB for i, v in current.items()):
                    return state
                previous = current
                delay_sec = 1.0
            else:
                if after_shutdown:
                    raise ValueError("Devices no longer exclusive to this observation")
                previous = {}

            time.sleep(min(delay_sec, _timeout(deadline_sec)))
            delay_sec = min(2 * delay_sec, MAX_IDLE_POLL_SEC)

    def container_arguments(self) -> list[str]:
        result = ["--runtime", "ascend"]
        for device in (*[f"davinci{device}" for device in self.devices], "davinci_manager", "devmm_svm", "hisi_hdc"):
            result += ["--device", f"/dev/{device}"]
        result += [
            "--mount",
            "type=bind,source=/usr/local/Ascend/driver,target=/usr/local/Ascend/driver,readonly",
            "-e",
            "ASCEND_VISIBLE_DEVICES=" + ",".join(map(str, self.devices)),
            "-e",
            "HCCL_NPU_SOCKET_PORT_RANGE=auto",
        ]

        # Ascend's container runtime maps selected host devices to local IDs.
        # HCCL allocates ports rather than sharing its fixed default with peers.
        return result
