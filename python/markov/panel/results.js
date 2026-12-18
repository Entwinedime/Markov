"use strict";

const gib = (bytes) => bytes == null ? "—" : (bytes / 2 ** 30).toFixed(3);
const seconds = (ns) => (ns / 1e9).toFixed(3);
const operationLabels = {
    "batch.prefill": "输入计算",
    "batch.decode": "逐步生成",
    "prepare.decode": "生成准备",
    "prepare.prefill": "输入准备",
    "forward.prefill": "输入前向",
    "forward.decode": "生成前向",
    "scheduler.idle_turn": "调度等待",
    frontend: "请求处理",
    source_client: "客户端收发与间隔",
    source_cpu: "沿用的 CPU 调用间隔",
    source_region: "沿用的控制间隔",
    bandwidth_reservation: "带宽等待",
    relative_deadline: "定时等待",
    other: "其余工作",
};
const scopeLabels = {
    thread_cpu: "CPU 线程",
    input_ready_thread_cpu: "CPU 线程",
    input_ready_caller_interval: "调用方",
    input_ready_group_interval: "最后一张卡的调用返回",
    caller_blocking_interval: "阻塞等待",
    current_stream_interval: "当前计算流",
    between_requests: "请求间隔",
    ingress: "接收",
    egress: "发送",
};

function memoryDetails(box, memory) {
    text(box, "h3", "推理服务占用");
    if (!memory) {
        text(box, "p", "这份结果没有内存估计。", "muted");
        return;
    }
    const count = memory.sources?.length || 0;
    if (count) {
        text(box, "p", `按模型布局和 ${count} 份独立观测估计正式请求期间的峰值。各卡按逻辑编号显示，峰值可能发生在不同时间。`, "hint");
    }
    const entries = memory.host ? [memory.host, ...memory.devices] : [];
    entries.forEach((domain) => {
        const name = domain.device == null ? "主机进程组 PSS" : `NPU ${domain.device}`;
        const value = domain.peak_bytes != null
            ? `${gib(domain.peak_bytes)} GiB（${domain.peak_request}）`
            : domain.known_allocation_bytes != null
              ? `已知分配 ${gib(domain.known_allocation_bytes)} GiB，峰值未知`
              : "缺少估计依据";
        text(box, "p", `${name}　${value}`, "reading");
    });
    if (memory.extrapolated)
        text(box, "p", "这次的工作量或资源组合没有直接的内存观测，部分开销沿用相近样本。具体范围见下方。", "notice");
    if (memory.status === "partial")
        text(box, "p", "只有部分内存域能估计。请检查下方的缺项。", "notice");
    if (memory.status === "unavailable")
        text(box, "p", "缺少匹配的独立观测，或该配置未完成执行。可展开查看原因。", "notice");
    rawDetails(box, "查看峰值组成、观测来源与适用范围", memory);
}

function prefetchNotice(box, rejected) {
    if (!rejected) return;
    text(box, "p", `预取停止后仍有 ${rejected} 次页复制完成，未计入命中（含预热，各卡合计）。读盘快慢可能改变命中长度，进而触发新的计算准备。`, "notice");
}

function pathDetails(box, row) {
    const path = row.bottlenecks;
    text(box, "h3", "哪些工作拖慢了响应");
    prefetchNotice(box, row.storage?.rank_rejected_copies);
    if (row.node_scale?.length)
        rawDetails(box, "耗时缩放规则和实际命中次数", row.node_scale);
    if (row.coverage?.extrapolated)
        text(box, "p", `${row.coverage.extrapolated} 次计时查询超出采样范围，结果含外推。`, "notice");
    if (row.time_extrapolation?.length)
        rawDetails(box, "对照采样范围与超出范围的工作量", row.time_extrapolation);
    if (!path) {
        text(box, "p", "这份结果未记录完整响应路径。", "muted");
        return;
    }
    text(box, "p", `沿最后一个响应向前追溯，以下各段共占 ${seconds(path.attributed_ns)} 秒。并发执行的工作只算阻塞响应的部分。`, "hint");
    for (const step of path.stages) {
        const proportion = path.formal_ns ? step.critical_ns / path.formal_ns : 0;
        const name = operationLabels[step.operation] || step.operation;
        const scope = scopeLabels[step.timing_scope];
        const line = text(box, "div", "", "path-row");
        const label = text(line, "span", scope ? `${name} · ${scope}` : name);
        label.title = [step.operation, step.timing_scope].join(" · ");
        text(line, "span", `${seconds(step.critical_ns)} 秒 · ${(proportion * 100).toFixed(1)}%`);
        const bar = text(line, "progress", "");
        bar.value = proportion;
    }
    if (path.unexplained_ns)
        text(box, "p", `仍有 ${seconds(path.unexplained_ns)} 秒无法归属。`, "notice");
    if (path.tied_joins)
        text(box, "p", `有 ${path.tied_joins} 处前驱同时完成。只展示其中一条路径，单独优化它可能无效。`, "hint");
    const part = path.longest;
    if (part) {
        const where = part.request_id == null ? "" : `，属于 ${part.request_id}`;
        const prev = part.predecessor?.operation;
        const cause = prev ? `，前一段是${operationLabels[prev] || prev}` : "";
        text(box, "p", `最长一段为${operationLabels[part.operation] || part.operation}，耗时 ${seconds(part.duration_ns)} 秒${where}${cause}。`);
    }
    if (path.suggested_scale)
        text(box, "p", "可将下方建议的工作耗时缩短 10% 再预测。实际节省多少取决于并行工作和调度变化。", "hint");
    rawDetails(box, "查看前驱、重叠时长和缩放建议", path);
}

function targetDetails(box, rows, selected) {
    const label = text(box, "label", "查看单个配置的预测依据"),
        select = document.createElement("select"),
        details = text(box, "div", "", "grid diagnostics");
    for (const row of rows) select.add(new Option(row.name, row.name));
    select.value = selected || rows[0].name;
    label.append(select);
    select.onchange = () => {
        details.replaceChildren();
        const row = rows[select.selectedIndex];
        memoryDetails(text(details, "div", ""), row.memory);
        pathDetails(text(details, "div", ""), row);
        if (row.work_layout?.formal_prefill) {
            const block = text(details, "div", "");
            text(block, "h3", "正式请求的专家分工");
            for (const [phase, data] of [["输入", row.work_layout.formal_prefill], ["生成", row.work_layout.formal_decode]]) {
                text(block, "p", `${phase}共 ${data.calls} 次前向，最长上下文 ${data.max_context_tokens} 个 token。CPU 处理 ${data.cpu_token_expert_pairs} 次专家分派，NPU 处理 ${data.npu_token_expert_pairs} 次。单层一次调用中最忙的 CPU 专家接收 ${data.max_tokens_per_cpu_expert} 个 token。`);
            }
            text(block, "p", "沿用基准的路由。只预测完整前向的耗时，内部计算、传输与等待可能重叠。", "hint");
        }
    };
    select.onchange();
}

function results(box, report) {
    const rows = report.candidates || report.cells;
    if (!rows) {
        rawDetails(box, "维护结果", report);
        return;
    }
    if (rows.some((row) => row.node_scale?.some((rule) => rule.matched_nodes && rule.factor !== 1)))
        text(box, "p", "本次模拟调整了部分工作的耗时。评价正常配置的性能前，请清空缩放规则并重新预测。", "notice");
    const missing = rows.filter((row) => row.status === "missing_costs");
    if (missing.length)
        text(
            box,
            "p",
            `${missing.length} 个配置缺少适用的成本数据，尚无完整耗时。可在共享预算内补采，或先导入同部署的独立数据再继续。`,
            "notice",
        );
    if (rows.some((row) => row.status === "resource_accounting_unavailable"))
        text(
            box,
            "p",
            "部分配置缺少当前排序所需的资源信息。耗时预测已保留；请检查结果中的具体缺项和资源声明。",
            "notice",
        );
    if (rows.some((row) => row.status === "resource_reservation_invalid"))
        text(
            box,
            "p",
            "声明的 base 非 KV 显存预留小于模型权重本身。请增加这项预留，并计入运行缓冲；这些配置没有参与费用排序。",
            "notice",
        );
    if (rows.some((row) => row.resource_reservation?.native_cpu_binding_checked === false))
        text(box, "p", "基准缺少物理核分布，无法确认每个线程池能完成绑核。部署前请重新采集基准。", "notice");
    rows.filter((row) => row.issue || row.cost_gaps?.length).forEach((row) =>
        text(box, "p", `${row.name} · ${issueText(row)}`, "notice"),
    );
    const baselineLabel = text(box, "label", "比较基准"),
        select = document.createElement("select");
    rows.forEach((row) => {
        const option = document.createElement("option");
        option.value = row.name;
        option.textContent = row.name;
        select.append(option);
    });
    select.value = report.baseline || rows[0]?.name || "";
    baselineLabel.append(select);
    if (report.objective === "minimum_time" && report.tied_fastest) {
        const explain = (name) => {
            const row = rows.find((entry) => entry.name === name);
            if (!row) return "无可行结果";
            const change = row.reduction_vs_baseline;
            const delta = change == null ? "" : `，相对 ${report.baseline} ${change < 0 ? "多" : "少"}用 ${Math.abs(change * 100).toFixed(2)}%`;
            return `${name}（${row.predicted_sec.toFixed(3)} 秒${delta}）`;
        };
        text(box, "p", `资源限制内最快为 ${report.tied_fastest.join("、") || "无"}。同时满足时间上限的最短方案为 ${explain(report.selected)}。`);
        if (report.thread_only) text(box, "p", `只调线程时建议 ${explain(report.thread_only.recommended)}。`);
        text(box, "p", `综合建议为 ${explain(report.recommended)}。允许比最快多用 ${Number((100 * report.time_tolerance).toFixed(3))}% 的时间。`);
        if (report.near_fastest.length > 1)
            text(box, "p", `同档候选有 ${report.near_fastest.join("、")}。依次优先节省线程、线程池和驻留专家名额。`, "hint");
        if (report.status === "incomplete") text(box, "p", "部分候选缺少依据，以上比较仅对可排序项有效。", "notice");
        text(box, "p", "正式服务峰值与 KV 容量为估计值。上线前请另查启动占用及实际分配。", "hint");
    } else if (report.selected !== undefined)
        text(
            box,
            "p",
            `${report.objective === "minimum_time" ? "资源限制内的耗时选择" : "时间约束下的成本选择"}：${report.selected || "无可行结果"}；最快：${report.fastest || "无"}。`,
        );
    const wrap = document.createElement("div");
    wrap.className = "table-scroll";
    box.append(wrap);
    const kt = rows[0]?.deployment?.framework === "ktransformers";
    const priced = report.candidates && report.objective !== "minimum_time";
    function draw() {
        wrap.replaceChildren();
        const table = document.createElement("table"),
            head = document.createElement("tr");
        [
            "配置",
            ...(kt ? ["CPU 线程", "NUMA 池", "NPU 驻留／CPU 卸载专家（每层）", "完整 KV 容量（token）"] : ["TP"]),
            "状态",
            "完整 HTTP（秒）",
            "相对基准",
            "主机峰值（GiB）",
            "最大单卡（GiB）",
            ...(priced ? ["每小时资源权重", "窗口资源权重"] : []),
        ].forEach((name) => text(head, "th", name));
        table.append(head);
        const base = rows.find((row) => row.name === select.value),
            baseTime = base?.predicted_sec ?? base?.formal_http_sec;
        rows.forEach((row) => {
            const tr = document.createElement("tr"),
                seconds = row.predicted_sec ?? row.formal_http_sec;
            const number = (value) =>
                value == null ? "—" : Number(value).toFixed(3);
            const work = { ...row.resource_reservation, ...row.work_layout };
            [
                row.name,
                ...(kt
                    ? [work.cpu_threads ?? "—", work.numa_pools ?? "—", `${work.resident_experts_per_layer ?? "—"}／${work.cpu_experts_per_layer ?? "—"}`, row.memory?.basis?.full_token_capacity ?? "—"]
                    : [row.deployment?.tensor_parallel ?? "—"]),
                labels[row.status] || row.status,
                number(seconds),
                baseTime && seconds != null
                    ? `${((seconds / baseTime - 1) * 100).toFixed(2)}%`
                    : "—",
                gib(row.memory?.host?.peak_bytes),
                gib(row.memory?.max_device_peak_bytes),
                ...(priced ? [number(row.hourly_cost_units), number(row.window_cost_units)] : []),
            ].forEach((value) => text(tr, "td", String(value)));
            table.append(tr);
        });
        wrap.append(table);
    }
    select.onchange = draw;
    draw();
    text(
        box,
        "p",
        "表中是正式 HTTP 窗口的预测。横线表示缺少依据。没有配对实测时无法判断误差，预测峰值也不能保证服务能启动。",
        "hint",
    );
    if (rows.length) targetDetails(box, rows, report.recommended || report.selected);
    if (report.qualification)
        text(
            box,
            "p",
            report.objective === "minimum_time"
                ? "只比较本次提供的候选，不计算资源费用。内存预留量不等于实测峰值，配置是否能部署仍需核对。"
                : "资源费用按声明的容量、带宽和单价计算，不包含模型启动和完整账单。适用范围见下方完整结果。",
            "hint",
        );
    rawDetails(box, "成本缺口、资源与适用范围（完整结果）", report);
}
