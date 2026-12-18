"""Prepare one inference capture and delegate device lifetime to the shared task owner."""

from __future__ import annotations

from dataclasses import asdict, replace
import fcntl
from pathlib import Path

from markov.artifacts.capture import DeviceCommand
from markov.artifacts.request import PredictionRequest, read_json
from markov.artifacts.workload import Workload
from markov.adapters.inference import capture_adapter
from markov.workflow.device_task import DeviceTask


class InferenceCapture:
    def __init__(
        self,
        request: PredictionRequest,
        profiling: bool = True,
        calibration: bool = False,
        workload: Workload | None = None,
        record_regions: bool = False,
    ) -> None:
        self.request = request
        self.settings = request.execution.capture
        if self.settings is not None:
            self.settings = replace(self.settings, devices=self.settings.devices[: request.deployment.tensor_parallel])
        self.semantic = profiling and self.settings is not None and self.settings.detail == "semantic"
        self.profiling = profiling
        self.calibration = calibration
        self.record_regions = record_regions
        self.workload = workload
        self.result_key = "manifest" if profiling else "calibration" if calibration else "observation"
        self.result_file = (
            "profile_manifest.json"
            if profiling
            else "region_measurements.json"
            if calibration
            else "normal_observation.json"
        )
        self.directory = request.execution.output / (
            "base" if profiling else "calibration" if calibration else "normal"
        )

    def run(self, recapture: bool = False, reuse: bool = False) -> dict:
        if self.request.base.manifest is not None:
            return self._run(recapture, reuse)
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "capture.lock").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return self._run(recapture, reuse)

    def _run(self, recapture: bool, reuse: bool) -> dict:
        adapter = capture_adapter(self.request.deployment.framework)
        if self.request.base.manifest is not None:
            if not self.profiling:
                raise ValueError("Normal measurement requires base.configuration; a trace is not a normal observation")
            if recapture:
                raise ValueError("Recapture needs base.configuration instead of an existing manifest")
            self.request.base.manifest.stat()
            return {"status": "reused", "manifest": str(self.request.base.manifest)}
        self.check_devices()
        workload = self.workload if self.workload is not None else Workload.load(self.request.workload)
        server = adapter.server_arguments(
            self.request.deployment, self.request.base.configuration, calibration=self.calibration
        )
        task = DeviceTask(self.settings, self.directory)
        task.recover()
        existing = task.state.get(self.result_key)
        if existing is not None and not recapture:
            if not reuse:
                raise ValueError(f"This task already completed at {existing}; request --recapture to repeat")
            self.check_reuse(Path(existing), workload, server)
            return {"status": "reused", self.result_key: existing, "capture_state": str(task.state_path)}

        model = Path(self.request.deployment.model)
        if not model.is_absolute() or not model.is_dir():
            raise ValueError("Inference capture needs deployment.model to name an absolute local model directory")
        environment = adapter.capture_environment(
            self.profiling and not self.semantic,
            self.calibration or self.record_regions,
            semantic=self.semantic,
        )
        payload = {
            "deployment": asdict(self.request.deployment),
            "configuration": self.request.base.configuration,
            "server": server,
            "environment": environment,
            "profiling": self.profiling and not self.semantic,
            "calibration": self.calibration,
            "record_regions": self.record_regions,
            "workload": asdict(workload),
        }
        if self.semantic:
            payload["semantic"] = True
        command = DeviceCommand(
            adapter.__name__,
            ("collect", "--input", "/capture/capture_input.json"),
            payload,
            self.result_file,
            self.result_key,
            ((model, "/model", False), *adapter.auxiliary_mounts(self.request.base.configuration)),
            payload["environment"],
            len(workload.requests),
            sum(len(row.input_ids) for row in workload.requests)
            if all(row.input_ids is not None for row in workload.requests)
            else None,
            sum(row.max_new_tokens for row in workload.requests),
            "workload_report.json",
            device_count=self.request.deployment.tensor_parallel,
        )
        return task.run(command)

    def check_reuse(self, artifact: Path, workload: Workload, server: dict) -> None:
        captured = read_json(artifact.parent / "capture_input.json")

        # Distinct host weight paths can resolve to the same container path.
        if (
            captured["deployment"] != asdict(self.request.deployment)
            or captured["server"] != server
            or captured.get("configuration") != self.request.base.configuration
            or Workload.parse(captured["workload"]) != workload
            or captured.get("semantic", False) != self.semantic
            or captured.get("observe_memory", False) != (self.settings is not None and self.settings.observe_memory)
        ):
            raise ValueError("This output belongs to different capture inputs; use a new output or explicit recapture")
        artifact.stat()

    def check_devices(self) -> None:
        if self.settings is None:
            raise ValueError("Set execution.capture with an image, devices and budget or supply base.manifest")
        if self.request.deployment.runtime != "ascend":
            raise ValueError("Inference capture currently supports the Ascend runtime")
        tp = self.request.deployment.tensor_parallel
        if len(self.settings.devices) < tp:
            raise ValueError(
                f"TP{tp} base needs {tp} devices, got {len(self.settings.devices)}. "
                "Extend execution.capture.devices or supply a matching base.manifest"
            )

    def preview(self, workload: Workload) -> dict:
        if self.request.base.manifest is not None:
            return {"status": "declared", "manifest": str(self.request.base.manifest)}
        self.check_devices()
        adapter = capture_adapter(self.request.deployment.framework)
        server = adapter.server_arguments(
            self.request.deployment, self.request.base.configuration, calibration=self.calibration
        )
        state = self.directory / "capture_state.json"
        if not state.exists():
            return {"status": "capture_required"}
        ledger = read_json(state)
        existing = ledger.get(self.result_key)
        if existing:
            self.check_reuse(Path(existing), workload, server)
            return {"status": "matching_capture", "manifest": existing}
        return {"status": "unfinished", "capture_state": str(state), "waiting_for": ledger.get("waiting_for")}
