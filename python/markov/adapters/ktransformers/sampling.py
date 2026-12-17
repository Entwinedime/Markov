"""Prepare shared, independent KT measurements for an entire target group."""

from dataclasses import asdict
from pathlib import Path

from markov.artifacts.capture import DeviceCommand
from markov.adapters.ktransformers.capture import auxiliary_mounts, capture_environment, server_arguments


def _sampling_workload(query):
    tokens = list(range(10, 10 + query - 1))
    lengths = sorted({1, min(query, max(2, query // 2)), query})
    patterns = [[1, *tokens[: length - 1]] for length in lengths]

    # Change routing at fixed length. Short queries can yield identical
    # permutations, so repeat only the first request for warm-up.
    for tail in (tokens[::-1], [10 + index % 32 for index in range(query - 1)]):
        sequence = [1, *tail]
        if sequence not in patterns:
            patterns.append(sequence)

    return {
        "formal_begin_index": 1,
        "drain_before_formal": False,
        "requests": [
            {
                "prompt": None,
                "input_ids": sequence,
                "max_new_tokens": 16,
                "ignore_eos": True,
                "return_logprob": False,
            }
            for sequence in [patterns[0], *patterns]
        ],
    }


def sampling_commands(deployment, report, requirements):
    features = [
        row["work"]["features"]
        for row in requirements
        if "work" in row and row["work"]["operation"].startswith("forward.")
    ]
    if not features:
        return []

    keys = {"cpu_threads": "kt_cpuinfer", "numa_pools": "kt_threadpool_count", "resident_experts": "kt_num_gpu_experts"}

    # Share extrema across the group instead of sampling each target/workload cell.
    selected = []
    for key in keys:
        for choose in (min, max):
            point = choose(features, key=lambda row: row[key])
            counts = tuple(int(point[key]) for key in keys)
            if counts not in selected:
                selected.append(counts)

    query = max(max(int(row["query_tokens"]) for row in features), int(report["sampling_context"]["max_query_tokens"]))
    workload = _sampling_workload(query)
    commands = []
    for counts in selected:
        configuration = {**report["sampling_context"]["configuration"], **dict(zip(keys.values(), counts))}
        environment = capture_environment(False, True)
        payload = {
            "deployment": asdict(deployment),
            "configuration": configuration,
            "server": server_arguments(deployment, configuration, calibration=True),
            "environment": environment,
            "profiling": False,
            "calibration": True,
            "record_regions": False,
            "workload": workload,
        }
        commands.append(
            DeviceCommand(
                "markov.adapters.ktransformers.capture",
                ("collect", "--input", "/capture/capture_input.json"),
                payload,
                "region_measurements.json",
                "calibration",
                ((Path(deployment.model), "/model", False), *auxiliary_mounts(configuration)),
                environment,
                len(workload["requests"]),
                sum(len(row["input_ids"]) for row in workload["requests"]),
                sum(row["max_new_tokens"] for row in workload["requests"]),
                "workload_report.json",
                "ktransformers_regions",
                ("runtime.kt.batch", "runtime.kt.placement"),
                device_count=deployment.tensor_parallel,
            )
        )
    return commands
