"""Make an editable CPU placement comparison from a KT prediction request."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

from markov.artifacts.request import PredictionRequest
from markov.artifacts.writing import write_json
from markov.workflow.search import SearchPolicy


def target(threads, pools, resident):
    return {
        "name": f"t{threads}_p{pools}_g{resident}",
        "configuration": {
            "kt_cpuinfer": threads,
            "kt_threadpool_count": pools,
            "kt_num_gpu_experts": resident,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the two inputs and run")
    parser.add_argument("--baseline", type=int, nargs=3, required=True, metavar=("THREADS", "POOLS", "RESIDENT"))
    parser.add_argument("--threads", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--pools", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--resident", type=int, nargs="+", default=[16, 24, 32])
    parser.add_argument("--cpu-limit", type=int, default=176)
    parser.add_argument("--host-reserve-gib", type=int, default=360)
    parser.add_argument("--host-peak-gib", type=int, default=320)
    parser.add_argument("--device-peak-gib", type=int, default=60)
    parser.add_argument("--minimum-kv-tokens", type=int, default=65536)
    parser.add_argument("--maximum-time-ratio", type=float, default=1.04)
    parser.add_argument("--time-tolerance", type=float, default=0.04)
    args = parser.parse_args()

    request = PredictionRequest.load(args.request)
    if request.deployment.framework != "ktransformers":
        parser.error("Use a KTransformers prediction request")

    choices = [tuple(args.baseline), *product(args.threads, args.pools, args.resident)]
    if any(min(choice) < 1 for choice in choices):
        parser.error("Threads, pools and resident experts must be positive")

    directory = args.output.resolve()
    document = request.document()
    document["targets"] = [target(*choice) for choice in dict.fromkeys(choices)]
    document["execution"]["output"] = str(directory)
    search = {
        "prediction": "request.json",
        "baseline": document["targets"][0]["name"],
        "objective": "minimum_time",
        "resource_limits": {
            "cpu_threads": args.cpu_limit,
            "host_memory_reserved_bytes": args.host_reserve_gib * 2**30,
            "host_peak_bytes": args.host_peak_gib * 2**30,
            "max_device_peak_bytes": args.device_peak_gib * 2**30,
        },
        "minimum_kv_tokens": args.minimum_kv_tokens,
        "maximum_time_ratio": args.maximum_time_ratio,
        "time_tolerance": args.time_tolerance,
    }
    SearchPolicy.parse(search)

    directory.mkdir(parents=True)
    write_json(directory / "request.json", document)
    write_json(directory / "search.json", search)
    print(directory / "search.json")


if __name__ == "__main__":
    main()
