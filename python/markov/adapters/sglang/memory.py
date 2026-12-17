"""Model Qwen's preallocated device pool and the host pages used by HiCache."""

from __future__ import annotations

from markov.adapters.ascend.memory_calibration import MemoryEstimate


def _serial_bf16(server: dict) -> bool:
    return (
        not server.get("quantization")
        and not server.get("cpu_offload_gb")
        and server.get("kv_cache_dtype") in (None, "auto", "bfloat16")
        and server["dtype"] == "bfloat16"
        and server["disable_cuda_graph"]
        and server["max_running_requests"] == 1
    )


def memory_layout(config: dict) -> dict:
    model = config["model_configuration"]
    server = config["server"]["arguments"]
    tp = config["deployment"]["tensor_parallel"]
    if (
        model["model_type"] != "qwen3"
        or not _serial_bf16(server)
        or model.get("quantization_config")
        or model.get("attention_bias")
        or model["num_key_value_heads"] % tp
    ):
        raise ValueError("Qwen memory needs eager serial BF16 with evenly sharded KV heads")
    if not server.get("page_size") or not server.get("max_total_tokens"):
        raise ValueError("Qwen calibration requires an explicit page size and device pool")
    if server.get("enable_hierarchical_cache") and (
        not server.get("hicache_ratio")
        or server.get("hicache_size")
        or server.get("hicache_io_backend") != "kernel_ascend"
        or server.get("hicache_mem_layout") != "page_first_direct"
    ):
        raise ValueError("Qwen memory requires ratio-sized direct Ascend host pages")

    # The Safetensors index includes norms once. Q/K head norms, layer norms
    # and the final norm stay replicated instead of being divided across ranks.
    indexed = config["device_memory"]["weight_lower_bound_bytes_per_rank"]
    if not indexed:
        raise ValueError("Missing unquantized Qwen tensor index")
    hidden, head, layers = model["hidden_size"], model["head_dim"], model["num_hidden_layers"]
    replicated = 2 * (layers * (2 * head + 2 * hidden) + hidden)
    local_heads = model["num_key_value_heads"] // tp
    return {
        "model_weight_bytes_per_rank": int(indexed + replicated * (tp - 1) / tp),
        "local_kv_bytes_per_token": 2 * 2 * layers * local_heads * head,
    }


def _pool(entry: dict) -> tuple[int, int, int]:
    """HostKVCache.__init__ and NPUMHATokenToKVPool._create_buffers add a spare page."""
    config = entry["configuration"]
    page = entry["runtime"].get("page_size") or config["page_size"]
    tokens = entry["runtime"].get("max_total_num_tokens") or config["max_total_tokens"]
    pages = tokens // page
    host = int(pages * page * config["hicache_ratio"]) // page + 1 if config.get("enable_hierarchical_cache") else 0
    return page, pages + 1, host


def _host_samples(estimate: MemoryEstimate, token_bytes: int) -> dict:
    points = {}
    for entry in estimate.evidence:
        page, _, capacity = _pool(entry)
        if capacity and entry["configuration"].get("hicache_write_policy") != "write_through":
            continue

        # RadixCache.cache_finished_req aligns committed KV to full pages.
        # HiRadixCache._inc_hit_count backs up new write-through prefixes
        # immediately. The last generated token has no corresponding forward.
        committed = 0
        for sample in entry["samples"]:
            previous = committed
            tokens = sample["input_tokens"] + sample["generated_tokens"] - 1
            committed += tokens // page - sample["cached_tokens"] // page
            host = sample["host"]
            if host is None:
                continue

            # Compile helpers can peak before this request's KV is copied.
            # Attribute only earlier writes while those helpers are present.
            visible = previous if host["helper_bytes"] else committed
            pool = min(visible, capacity) * page * token_bytes * len(estimate.devices)
            runtime = host["peak_bytes"] - pool - host["helper_bytes"]
            if runtime < 0:
                continue
            parts = {
                "service_and_workspace": runtime,
                "temporary_processes": host["helper_bytes"],
                "host_kv_pages": pool,
            }
            estimate.observe(points, sample["max_prefill_tokens"], parts)
    return points


def _project_host(cell: dict, estimate: MemoryEstimate, token_bytes: int) -> None:
    if any(request.get("host_written_rank_pages") is None for request in cell["requests"]):
        estimate.issues.append("Missing completed host-page writes at response boundaries")
        return
    estimate.project_host(_host_samples(estimate, token_bytes))
    if not estimate.host:
        return

    # HostKVCache.alloc consumes the head of the free list and free appends
    # slots at its tail. Rewrites and uneven rank progress make this an upper bound.
    slots = cell["cache_capacity_pages"]["host"] * len(estimate.devices)
    page_bytes = cell["configuration"]["page_size"] * token_bytes
    current = lower = upper = unchanged = 0
    rows = iter(estimate.host)
    for request in cell["requests"]:
        previous = current
        current = min(slots, request["host_written_rank_pages"]) * page_bytes
        if not request["formal"]:
            continue
        row = next(rows)
        anchor = row["host_kv_pages"]
        unchanged = max(unchanged, sum(row.values()))
        lower = max(lower, sum(row.values()) - anchor)

        # Compare simultaneous allocations on both sides of the write.
        # Compilation has ended by the time the new prefix is backed up.
        if previous + row["temporary_processes"] > current:
            row["host_kv_pages"] = previous
        else:
            row.update(host_kv_pages=current, temporary_processes=0)
        upper = max(upper, sum(row.values()) + anchor)

    estimate.basis.update(
        host_written_payload_upper_bytes=current,
        host_pss_without_page_adjustment_bytes=unchanged,
        host_pss_visibility_range_bytes=[lower, upper],
    )


def estimate_memory(cell: dict, evidence: list[dict]) -> dict:
    estimate = MemoryEstimate(cell, evidence)
    reservation = cell["resource_reservation"]
    weights = reservation.get("model_weight_bytes_per_rank")
    kv = int(reservation["device_kv_bytes_per_rank"])
    if weights is None:
        estimate.issues.append("Missing dense BF16 weight layout")
        return estimate.report()
    if not _serial_bf16(cell["configuration"]):
        estimate.issues.append("Qwen memory requires the eager serial BF16 serving layout")
        return estimate.report()
    estimate.device_lower_bound = weights + kv
    if not estimate.requests:
        return estimate.report()

    unit = int(cell["work_layout"]["local_kv_bytes_per_token"])
    layout = estimate.evidence[0]["layout"]
    if layout["local_kv_bytes_per_token"] != unit or layout["model_weight_bytes_per_rank"] != weights:
        estimate.issues.append("Calibration and target have different weight or KV geometry")
        return estimate.report()

    participants = len(estimate.devices)
    for key in ("page_size", "max_total_tokens", "enable_hierarchical_cache", "hicache_ratio", "hicache_write_policy"):
        if not any(entry["configuration"].get(key) == cell["configuration"].get(key) for entry in estimate.evidence):
            estimate.extrapolation.add(f"Unobserved {key}; allocator overhead transferred")
    estimate.basis.update(
        host_pool_allocation_bytes=participants * int(reservation["host_kv_bytes_per_rank"]),
        peak_active_host_pages=estimate.requests[-1][0]["peak_host_pages"],
        peak_active_device_pages=estimate.requests[-1][0]["peak_device_pages"],
    )
    estimate.limitations.extend(
        [
            "Device KV is allocated once, including the extra page. Active pages stay inside the pool.",
            "Written host pages are assumed visible in PSS up to pool capacity. The sensitivity range varies visible calibration and target payloads independently from zero to that limit.",
            "Only earlier writes count while temporary compiler processes are active. The estimate uses completed writes under the target policy.",
            "Page-first direct transfers use the existing pools. File cache and storage capacity are outside process PSS.",
        ]
    )
    _project_host(cell, estimate, unit)

    observations = []
    for entry in estimate.evidence:
        page, pages, _ = _pool(entry)
        observations.append((entry, weights + unit * page * pages))
    estimate.project_devices(observations, {"model_weights": weights, "kv_pool": kv})
    return estimate.report()
