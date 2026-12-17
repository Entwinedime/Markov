"""Import independent complete KT forwards into the shared performance database."""

from dataclasses import asdict
from decimal import Decimal
import json

from markov.artifacts.performance import Measurement
from markov.artifacts.request import Deployment, read_json
from markov.adapters.ktransformers.probe import IMPLEMENTATION, TIMING_SCOPE


# Native LLAMAFILE dispatch and gate/up job geometry for this deployment.
GROUP_MIN_LEN = 10
QK_K = 256


def work_features(layers, query, context_tokens, resident, threads, pools, expert_blocks):
    cpu_pairs = npu_pairs = active_cpu = active_npu = 0
    load_excess = 0.0
    for layer in layers:
        counts = layer["moe"]["expert_counts"]
        cpu, npu = counts[resident:], counts[:resident]
        pairs = sum(cpu)
        cpu_pairs += pairs
        npu_pairs += sum(npu)
        active_cpu += sum(count > 0 for count in cpu)
        active_npu += sum(count > 0 for count in npu)

        # forward_many assigns all tokens of one expert slice to one worker.
        # Count only the work above perfect balance, in full-width pairs.
        if query >= GROUP_MIN_LEN:
            load_excess += max(0.0, max(cpu) / expert_blocks - pairs / threads)

    return {
        "query_tokens": query,
        "context_tokens": context_tokens,
        "attention_pairs": query * (2 * context_tokens - query + 1) / 2,
        "layers": len(layers),
        "cpu_token_expert_pairs": cpu_pairs,
        "npu_token_expert_pairs": npu_pairs,
        "active_cpu_experts": active_cpu,
        "active_npu_experts": active_npu,
        "cpu_threads": threads,
        "numa_pools": pools,
        "resident_experts": resident,
        "cpu_pairs_per_thread": cpu_pairs / threads,
        "cpu_expert_load_excess": load_excess,
        "active_cpu_experts_per_pool": active_cpu / pools,
    }


def metadata(path):
    result = read_json(path)
    if (
        result["kind"] != "independent_kt_measurements"
        or result["status"] != "completed"
        or result["profiling"]
        or not result["files"]
        or result.get("timing_scope") != TIMING_SCOPE
    ):
        raise ValueError(f"KT independent measurement is incomplete: {path}")
    return result


def context(captured, deployment):
    current = asdict(Deployment.parse(captured["deployment"]))
    if current != deployment:
        raise ValueError("KT measurements belong to another deployment")
    settings = captured["configuration"]

    # Resource counts are work variables. Topology qualifies their placement
    # while the measured CPU mask, quota and execution policy stay identical.
    return {
        **current,
        "kt_method": settings["kt_method"],
        "quantization": settings["quantization"],
        "disable_cuda_graph": settings["disable_cuda_graph"],
        "disable_overlap_schedule": settings["disable_overlap_schedule"],
        "placement": settings.get("kt_expert_placement_strategy", "prefix"),
        "timing_scope": captured.get("timing_scope"),
        "resource_envelope": {
            key: value for key, value in captured["resource_envelope"].items() if key != "numa_core_cpu_ids"
        },
    }


def recipes(captured):
    predictors = {
        "prefill": ["cpu_pairs_per_thread", "cpu_expert_load_excess", "active_cpu_experts"],
        "decode": ["cpu_pairs_per_thread", "context_tokens"],
    }

    # Work proxies may extrapolate. Query length and resource counts stay
    # bounded by independent observations even without a fitted coefficient.
    envelope = ["layers", "query_tokens", "cpu_threads", "numa_pools", "resident_experts"]
    proxies = [
        "context_tokens",
        "attention_pairs",
        "cpu_token_expert_pairs",
        "npu_token_expert_pairs",
        "active_cpu_experts",
        "active_npu_experts",
        "cpu_pairs_per_thread",
        "cpu_expert_load_excess",
        "active_cpu_experts_per_pool",
    ]

    return {
        (f"forward.{phase}", IMPLEMENTATION, TIMING_SCOPE): {
            "feature": predictors[phase],
            "nonnegative": True,
            "coverage_features": [name for name in envelope + proxies if name not in predictors[phase]],
            "extrapolation_features": proxies,
            "limitations": [
                "Forward includes dense, attention, MoE and transfers. Internal overlap prevents device attribution.",
                "Prefill adds indivisible expert jobs and active CPU experts to the average work per thread.",
                "Decode context length is a proxy. Small timing differences across thread counts can reverse.",
                "Base routing remains uncertain. Pool count alone has no fitted speedup.",
                "Stream synchronization and routing probes can perturb timing. Caller work is outside the forward.",
            ],
        }
        for phase in captured["phases"]
    }


def measurements(path, captured):
    settings = captured["configuration"]
    width = read_json(path.parent / "config.json")["model_configuration"]["moe_intermediate_size"]
    if width <= 0 or width % QK_K:
        raise ValueError("KT expert width does not contain whole LLAMAFILE gate/up blocks")

    position = 0
    for name in captured["files"]:
        source = (path.parent / name).resolve()
        if not source.is_relative_to(path.parent.resolve()):
            raise ValueError("KT measurement file escapes its capture directory")
        with source.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event["name"] != "runtime.kt.batch":
                    continue

                fields = event["args"]
                if (
                    fields["status"] != "returned"
                    or fields["implementation"] != IMPLEMENTATION
                    or fields.get("timing_scope") != TIMING_SCOPE
                ):
                    raise ValueError("KT independent forward failed or uses another implementation")
                warmup = all(
                    int(rid.removeprefix("request_")) < captured["formal_begin_index"] for rid in fields["request_ids"]
                )

                query = fields["query_tokens"]
                if not fields["layers"] or fields["context_tokens"] < query:
                    raise ValueError("KT independent forward has incomplete routing or context")
                for layer in fields["layers"]:
                    moe = layer["moe"]
                    if (
                        len(moe["expert_counts"]) != moe["experts"]
                        or sum(moe["expert_counts"]) != query * moe["top_k"]
                        or (moe["cpu_threads"], moe["numa_pools"], moe["resident_experts"])
                        != (settings["kt_cpuinfer"], settings["kt_threadpool_count"], settings["kt_num_gpu_experts"])
                    ):
                        raise ValueError("KT independent routing or resources disagree with the capture")

                features = work_features(
                    fields["layers"],
                    query,
                    fields["context_tokens"],
                    settings["kt_num_gpu_experts"],
                    settings["kt_cpuinfer"],
                    settings["kt_threadpool_count"],
                    width // QK_K,
                )
                position += 1
                yield Measurement(
                    position,
                    "closed_forward",
                    f"forward.{fields['phase']}",
                    IMPLEMENTATION,
                    TIMING_SCOPE,
                    features,
                    int(Decimal(str(event["dur"])) * 1000),
                    warmup,
                )
