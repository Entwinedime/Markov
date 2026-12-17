"""Resource and cumulative-use limits for a real base capture."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time

from markov.artifacts.request import positive_integer, reject_unknown, required_text


def capture_origin(directory: Path) -> dict[str, str | float]:
    """Identify one real collection; moving its files preserves this origin."""
    return {"directory": str(directory.resolve()), "started_at_sec": time.time()}


def parse_budget(raw: dict) -> dict[str, int]:
    fields = {"starts", "wall_sec", "requests", "input_tokens", "output_tokens", "retained_mib"}
    reject_unknown(raw, fields, "capture budget")
    return {key: positive_integer(raw[key], f"budget.{key}") for key in sorted(fields)}


@dataclass(frozen=True)
class DeviceCommand:
    module: str
    arguments: tuple[str, ...]
    payload: dict
    artifact: str
    result_key: str
    mounts: tuple[tuple[Path, str, bool], ...] = ()
    environment: dict[str, str] = field(default_factory=dict)
    requests: int = 0
    input_tokens: int | None = 0
    output_tokens: int = 0
    usage_file: str | None = None
    measurement_adapter: str | None = None
    required_measurement_ports: tuple[str, ...] = ()
    device_count: int = 1


@dataclass(frozen=True)
class CaptureSettings:
    image: str
    devices: tuple[int, ...]
    memory_limit_gib: int
    cpus: int
    budget: dict[str, int]
    detail: str = "diagnostic"
    cpu_set: str | None = None
    observe_memory: bool = False

    @classmethod
    def parse(cls, raw: dict) -> CaptureSettings:
        reject_unknown(
            raw,
            {"image", "devices", "memory_limit_gib", "cpus", "budget", "detail", "cpu_set", "observe_memory"},
            "capture",
        )
        devices = raw["devices"]
        if (
            not isinstance(devices, list)
            or not devices
            or any(type(device) is not int or device < 0 for device in devices)
            or len(set(devices)) != len(devices)
        ):
            raise ValueError("capture.devices must be unique nonnegative device indices")
        budget = parse_budget(raw["budget"])
        detail = raw.get("detail", "diagnostic")
        if detail not in ("semantic", "diagnostic"):
            raise ValueError("capture.detail must be semantic or diagnostic")
        observe_memory = raw.get("observe_memory", False)
        if type(observe_memory) is not bool:
            raise ValueError("capture.observe_memory must be a boolean")

        return cls(
            required_text(raw["image"], "capture.image"),
            tuple(devices),
            positive_integer(raw["memory_limit_gib"], "capture.memory_limit_gib"),
            positive_integer(raw["cpus"], "capture.cpus"),
            budget,
            detail,
            required_text(raw["cpu_set"], "capture.cpu_set") if "cpu_set" in raw else None,
            observe_memory,
        )
