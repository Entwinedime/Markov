"""Collect serial requests through the inference adapters' common HTTP contract."""

from __future__ import annotations

import json
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Iterator
import urllib.error
import urllib.request

from markov.artifacts.writing import write_json


def encode_inputs(
    requests: list[dict], model_path: str, input_budget: int, trust_remote_code: bool = False, *, tokenizer=None
) -> None:
    """Fill text requests in place before startup, within the remaining token budget."""
    if tokenizer is None and any(row["prompt"] is not None for row in requests):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=trust_remote_code
        )

    for row in requests:
        if row["input_ids"] is None:
            row["input_ids"] = tokenizer.encode(row["prompt"])

    if sum(len(row["input_ids"]) for row in requests) > input_budget:
        raise ValueError("The tokenized workload exceeds the remaining input-token budget")


class SerialHttpClient:
    def __init__(self, directory: Path, formal_begin_index: int, deadline_sec: float) -> None:
        self.directory = directory
        self.formal_begin_index = formal_begin_index
        self.deadline_sec = deadline_sec
        self.client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.rows = []

    def remaining_sec(self) -> float:
        value = self.deadline_sec - time.monotonic()
        if value <= 0:
            raise TimeoutError("Capture wall-time budget reached")
        return value

    def http(self, route: str, body: dict | None = None) -> tuple[bytes, int, int]:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            "http://127.0.0.1:30000" + route, data=data, headers={"Content-Type": "application/json"}
        )
        begin_ns = time.time_ns()
        with self.client.open(request, timeout=self.remaining_sec()) as response:
            payload = response.read()
        end_ns = time.time_ns()
        return payload, begin_ns, end_ns

    def request(self, ordinal: int, item: dict) -> None:
        identity = f"request_{ordinal}"
        body = {
            "rid": identity,
            "input_ids": item["input_ids"],
            "return_logprob": item["return_logprob"],
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": item["max_new_tokens"],
                "ignore_eos": item["ignore_eos"],
            },
        }
        row = {
            "kind": "request",
            "logical_request_id": identity,
            "measure": ordinal >= self.formal_begin_index,
            "input_tokens": len(item["input_ids"]),
            "max_new_tokens": item["max_new_tokens"],
            "status": "running",
        }
        self.rows.append(row)
        write_json(self.directory / "workload_report.json", {"requests": self.rows})
        try:
            payload, begin_ns, end_ns = self.http("/generate", body)
            response = json.loads(payload)
        except Exception as error:
            row.update(status="error", error=str(error))
            write_json(self.directory / "workload_report.json", {"requests": self.rows})
            raise
        row.update(
            status="ok",
            start_time_ms=self.milliseconds(begin_ns),
            end_time_ms=self.milliseconds(end_ns),
            generated_tokens=response["meta_info"]["completion_tokens"],
            response=response,
        )

        finish = response["meta_info"]["finish_reason"]
        if finish["type"] in ("abort", "error") or (
            item["ignore_eos"] and row["generated_tokens"] != item["max_new_tokens"]
        ):
            row.update(status="error", error="The runtime aborted or changed the requested fixed output count")

        write_json(self.directory / "workload_report.json", {"requests": self.rows})
        if row["status"] == "error":
            raise ValueError(row["error"])

    @staticmethod
    def milliseconds(ns: int) -> str:
        return f"{ns // 1_000_000}.{ns % 1_000_000:06d}"

    def record_memory_layout(self) -> None:
        """Read resolved pool sizes after the last independent calibration response."""
        path = self.directory / "memory_runtime.json"
        try:
            payload, _, _ = self.http("/server_info")
            info = json.loads(payload)
            if not isinstance(info, dict) or not isinstance(info.get("internal_states", []), list):
                raise ValueError("Missing server memory layout")
        except (OSError, ValueError) as error:
            write_json(path, {"status": "unavailable", "issue": str(error)})
            return

        fields = (
            "version",
            "max_total_num_tokens",
            "kv_cache_dtype",
            "page_size",
            "mem_fraction_static",
            "swa_full_tokens_ratio",
        )
        layout = {key: info[key] for key in fields if key in info}
        layout["internal_states"] = [
            {"memory_usage": state.get("memory_usage")}
            for state in info.get("internal_states", [])
            if isinstance(state, dict)
        ]
        write_json(path, layout)


@contextmanager
def inference_server(command: list[str], client: SerialHttpClient, plan: dict) -> Iterator[bytes]:
    """Own the server process group through readiness, work and bounded shutdown."""
    with (client.directory / "server.log").open("w", encoding="utf-8") as log:
        observe = plan.get("observe_memory", False)
        lifecycle = client.directory / "memory_server.json"
        launched = time.time_ns()
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        timing = {"pid": server.pid, "launched_ns": launched}
        try:
            if observe:
                write_json(lifecycle, timing)

            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"Inference server exited with {server.returncode}; see server.log")
                try:
                    payload, _, _ = client.http("/model_info")
                    break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(min(0.5, client.remaining_sec()))

            if observe:
                timing["ready_ns"] = time.time_ns()
                write_json(lifecycle, timing)
            yield payload

            if observe and plan["calibration"]:
                client.record_memory_layout()
        finally:
            stopping = time.time_ns()
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=15)
            if observe:
                write_json(lifecycle, {**timing, "stopping_ns": stopping, "stopped_ns": time.time_ns()})
