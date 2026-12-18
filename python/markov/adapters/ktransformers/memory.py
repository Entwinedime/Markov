"""Resident expert copies and automatic DeepSeek V4 KV allocation on Ascend."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean

from markov.adapters.ascend.memory_calibration import MemoryEstimate
from markov.adapters.ktransformers.capture import DEFAULT_CHUNK_SIZE, KV_POOL_DEFAULTS


def _weights(path: Path, experts: int) -> tuple[int, int]:
    """Measure payloads including scales from Safetensors headers. MTP is disabled."""
    fixed = 0
    routed = [0] * experts
    for file in sorted(path.glob("*.safetensors")):
        with file.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size < file.stat().st_size:
                raise ValueError(f"Invalid tensor header in {file.name}")
            tensors = json.loads(stream.read(size))

        for name, tensor in tensors.items():
            if name == "__metadata__" or name.startswith("mtp."):
                continue
            begin, end = tensor["data_offsets"]
            if ".ffn.experts." in name:
                if tensor["dtype"] != ("F32" if name.endswith(".weight_scale") else "I8"):
                    raise ValueError("Expected int8 NPU expert tensors with float32 scales")
                index = int(name.split(".ffn.experts.")[1].split(".")[0])
                routed[index] += end - begin
            else:
                fixed += end - begin

    if not fixed or not all(routed) or len(set(routed)) != 1:
        raise ValueError("Missing or non-uniform KT expert tensor payloads")
    return fixed, routed[0]


def _packed_experts(file: Path) -> int:
    """Count MXFP4 blocks in the per-layer GGUF v3 layout used by LLAMAFILE."""
    with file.open("rb") as stream:
        if stream.read(8) != b"GGUF\x03\x00\x00\x00":
            raise ValueError("Expected GGUF v3 expert weights")

        def number(size: int) -> int:
            raw = stream.read(size)
            if len(raw) != size:
                raise ValueError(f"Truncated expert header in {file.name}")
            return int.from_bytes(raw, "little")

        tensors = number(8)
        for _ in range(number(8)):
            stream.seek(number(8), 1)
            kind = number(4)
            if kind not in (4, 8):
                raise ValueError("Expected uint32 and string metadata in expert GGUF")
            stream.seek(4 if kind == 4 else number(8), 1)

        payload = 0
        for _ in range(tensors):
            stream.seek(number(8), 1)
            elements = math.prod(number(8) for _ in range(number(4)))
            if number(4) != 39 or elements % 32:
                raise ValueError("KT CPU expert memory requires MXFP4 tensors")
            payload += elements // 32 * 17
            stream.seek(8, 1)
        if not payload or stream.tell() + payload > file.stat().st_size:
            raise ValueError("Missing GGUF expert payload")
        return payload


def memory_layout(config: dict) -> dict:
    model = config["model_configuration"]
    server = config["server"]["arguments"]
    if (
        model["model_type"] != "deepseek_v4"
        or server["kt_method"] != "LLAMAFILE"
        or server["quantization"] != "compressed-tensors"
        or server["max_running_requests"] != 1
        or server.get("max_total_tokens")
        or server.get("speculative_algorithm")
    ):
        raise ValueError("KT memory needs serial compressed-tensors inference with automatic KV sizing")

    layers = model["num_hidden_layers"]
    ratios = model["compress_ratios"][:layers]
    fixed, expert = _weights(Path(config["deployment"]["model"]), model["n_routed_experts"])
    pattern = config["configuration"]["kt_weight_path"]
    files = [Path(pattern.format(layer_idx=layer)) for layer in range(layers)]
    return {
        "fixed_weight_bytes": fixed,
        "expert_bytes_per_resident_slot": expert,
        "gguf_file_bytes": sum(file.stat().st_size for file in files),
        "packed_expert_bytes": sum(_packed_experts(file) for file in files),
        "layers": layers,
        "c4_layers": ratios.count(4),
        "c128_layers": ratios.count(128),
        "head_dim": model["head_dim"],
        "rope_dim": model["qk_rope_head_dim"],
        "index_dim": model["index_head_dim"],
        "window": model["sliding_window_size"],
    }


def _budget_per_token(layout: dict, ratio: float) -> float:
    """Match DSV4PoolConfigurator._get_bytes_per_full_token, distinct from NPU storage."""
    head, index = layout["head_dim"], layout["index_dim"]
    kv = head + layout["rope_dim"] + 8
    vectors = layout["layers"] * ratio + layout["c4_layers"] / 4 + layout["c128_layers"] / 128
    index_bytes = index + index // 128 * 4

    # get_compress_state_ring_size(4, False) reserves eight slots. Each
    # stores overlapping key and score pairs in FP32 for attention and index.
    ring = ratio * 8 / layout["window"] * 4 * (head + index) * 4
    return vectors * kv + layout["c4_layers"] * (index_bytes / 4 + ring)


def _device(layout: dict, resident: int, tokens: int, page: int, ratio: float) -> dict:
    """Ascend allocates BF16 vectors, both C4 index buffers and paged FP32 state."""
    head, index = layout["head_dim"], layout["index_dim"]
    c4, c128 = layout["c4_layers"], layout["c128_layers"]

    def padded(size: int, block: int = page) -> int:
        """NPUDeepSeekV4SingleKVPool.create_buffer allocates an extra global page."""
        return (size + block + 1) // block * block

    def state_slots(compression: int) -> int:
        """Native npu_state_pool_size uses 1.8× tail headroom for one serial request."""
        usable = max(2, math.ceil(1.8 * compression / page) + 1)

        # NPUCompressStatePool.__init__ adds page zero as the kernel skip sentinel.
        return (usable + 1) * page

    # DSV4PoolConfigurator._compute_dsv4_sizes splits the full-token budget.
    swa = int(tokens * ratio) // page * page
    vectors = layout["layers"] * padded(swa) + c4 * padded(tokens // 4) + c128 * padded(tokens // 128)

    # NPUDeepSeekV4IndexerPool._create_buffer keeps the packed index and
    # allocates separate INT8 keys and FP16 scales on global pages.
    packed = padded(tokens // 4, page // 4) * (index + index // 128 * 4)
    dedicated = padded(tokens // 4) * (index + 2)
    state = c4 * state_slots(4) * 4 * (head + index) + c128 * state_slots(128) * 2 * head
    return {
        "shared_weights": layout["fixed_weight_bytes"],
        "resident_experts": layout["expert_bytes_per_resident_slot"] * resident,
        "kv_pool": vectors * head * 2,
        "index_buffers": c4 * (packed + dedicated),
        "compression_state": state * 4,
    }


def _project_device(estimate: MemoryEstimate, resident: int, configuration: dict) -> None:
    layout = estimate.evidence[0]["layout"]
    weight = layout["expert_bytes_per_resident_slot"]

    # The cell contains the user's KT settings, without the adapter defaults.
    # _deepseek_v4_overrides replaces ServerArgs' generic SWA default on NPU.
    sizing = {key: configuration.get(key, default) for key, default in KV_POOL_DEFAULTS.items()}
    ratio = configuration.get("swa_full_tokens_ratio", 0.8)
    sizing["swa_full_tokens_ratio"] = 0.1 if ratio == 0.8 else ratio
    sizing["kv_cache_dtype"] = "bfloat16"
    estimate.basis["automatic_pool_policy"] = sizing
    if configuration.get("max_total_tokens") or not all(sizing.values()):
        estimate.issues.append("KT requires an automatic BF16 KV pool with known sizing parameters")
        return

    page, ratio = sizing["page_size"], sizing["swa_full_tokens_ratio"]
    nominal = _budget_per_token(layout, ratio)
    capacities = []
    observations = []
    for entry in estimate.evidence:
        runtime = entry["runtime"]
        tokens = runtime.get("max_total_num_tokens")
        if not tokens or any(runtime.get(key) != value for key, value in sizing.items()):
            continue

        # Fixed reserves cancel. Convert the change in expert payload into
        # token capacity using the configurator's sizing rule.
        base = entry["configuration"]["kt_num_gpu_experts"]
        capacities.append(tokens + (base - resident) * weight / nominal)
        allocated = _device(layout, base, tokens, page, ratio)
        observations.append((entry, sum(allocated.values())))

    if not observations:
        estimate.issues.append("No KT calibration matches the target automatic BF16 KV sizing policy")
        return
    tokens = int(mean(capacities)) // page * page
    if tokens <= 0:
        estimate.issues.append("No inferred capacity remains after expert placement")
        return
    estimate.basis.update(
        full_token_capacity=tokens,
        nominal_bytes_per_token=nominal,
        capacity_spread_tokens=round(max(capacities) - min(capacities)),
    )
    estimate.project_devices(observations, _device(layout, resident, tokens, page, ratio))


def estimate_memory(cell: dict, evidence: list[dict]) -> dict:
    config = cell["configuration"]
    compatible = [
        entry
        for entry in evidence
        if entry["status"] == "unavailable" or entry["configuration"]["kt_weight_path"] == config["kt_weight_path"]
    ]
    estimate = MemoryEstimate(cell, compatible)
    if len(compatible) != len(evidence):
        estimate.issues.append("Excluded independent captures with different KT expert weight paths")
    if not estimate.evidence:
        return estimate.report()
    if (
        config.get("quantization", "compressed-tensors") != "compressed-tensors"
        or config.get("kt_method", "LLAMAFILE") != "LLAMAFILE"
    ):
        estimate.issues.append("KT expert weight format differs from memory calibration")
        return estimate.report()
    resident, pools = config["kt_num_gpu_experts"], config["kt_threadpool_count"]
    layout = estimate.evidence[0]["layout"]
    estimate.device_lower_bound = layout["fixed_weight_bytes"] + layout["expert_bytes_per_resident_slot"] * resident
    estimate.host_lower_bound = layout["packed_expert_bytes"] if pools > 1 else None
    if not estimate.requests:
        return estimate.report()

    for key in ("kt_cpuinfer", "kt_threadpool_count", "kt_num_gpu_experts"):
        if not any(config[key] == entry["configuration"][key] for entry in estimate.evidence):
            estimate.extrapolation.add(f"Unobserved {key}; worker and allocator overhead transferred")
    estimate.limitations.extend(
        [
            "Multi-pool LLAMAFILE copies all routed experts across pools. NPU placement does not shrink this copy.",
            "File PSS includes other mappings. Estimated GGUF residency is capped at mapped file size and can change under pressure.",
        ]
    )
    estimate.basis.update(gguf_file_bytes=layout["gguf_file_bytes"], packed_expert_bytes=layout["packed_expert_bytes"])

    _project_host(estimate, config, layout)
    _project_device(estimate, resident, config)
    return estimate.report()


def _project_host(estimate: MemoryEstimate, config: dict, layout: dict) -> None:
    # One pool aliases GGUF. Multiple pools own disjoint expert slices,
    # plus separate output buffers shared across layers. Virtual workspace
    # size is not resident memory, so transfer a simultaneous PSS sample.
    pools = config["kt_threadpool_count"]
    chunk = config.get("chunked_prefill_size", DEFAULT_CHUNK_SIZE)
    copy = estimate.host_lower_bound or 0
    groups = {}
    for entry in estimate.evidence:
        measured = entry["configuration"]
        count = measured["kt_threadpool_count"]
        if (pools == 1) != (count == 1) or measured.get("chunked_prefill_size", DEFAULT_CHUNK_SIZE) != chunk:
            continue

        for sample in entry["samples"]:
            host = sample["host"]
            if not host or host["resident_anon_bytes"] < copy or not host["resident_file_bytes"]:
                continue
            parts = {
                "gguf_mapping": min(host["resident_file_bytes"], layout["gguf_file_bytes"]),
                "numa_expert_copy": copy,
                "temporary_processes": host["helper_bytes"],
            }
            parts["service_and_workspace"] = host["peak_bytes"] - sum(parts.values())
            estimate.observe(groups.setdefault(count, {}), sample["max_prefill_tokens"], parts)

    if not groups:
        estimate.issues.append("No KT host samples with the same GGUF ownership and prefill chunk size")
        return

    count = min((n for n in groups if n >= pools), default=max(groups))
    if count != pools:
        estimate.extrapolation.add(f"Host workspace transferred from {count} NUMA pools")
    estimate.basis.update(host_sample_pools=count, chunked_prefill_size=chunk)
    estimate.project_host(groups[count])
