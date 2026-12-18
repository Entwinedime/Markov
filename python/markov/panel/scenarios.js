"use strict";

// The local pool is a read-only index. Only a production request is imported.
function offerScenarios(directory) {
    $("pool").hidden = false;
    const open = $("open-pool");
    open.onclick = () =>
        safely(async () => {
            const scenes = await api("/api/pool");
            browseScenarios(scenes, directory);
            $("pool-browser").hidden = false;
            open.hidden = true;
        }, open);
}

function showPoolResult(card, scene, point) {
    const result =
        point.predicted_sec == null
            ? (labels[point.status] || point.status) +
              " · " +
              issueText(point)
            : `预计 ${point.predicted_sec.toFixed(3)} 秒`;
    const reference = point.n
        ? `${point.n} 次实测均值 ${point.mean_sec.toFixed(3)} 秒`
        : "暂无配对实测";
    const error =
        point.ape_percent == null
            ? ""
            : ` · 误差 ${point.ape_percent.toFixed(2)}%`;
    text(card, "p", "基准 · " + point.base);
    text(card, "p", result + " · " + reference + error);
    if (point.selection) {
        const choice = point.selection;
        const marks = [
            [choice.baseline === point.target, "比较起点"],
            [choice.ties_fastest || choice.fastest === point.target, "最快"],
            [choice.within_tolerance, "时间同档"],
            [choice.selected === point.target, "满足约束的首选"],
            [choice.thread_only_recommended === point.target, "只调线程的建议"],
            [choice.recommended === point.target, choice.objective === "minimum_time" ? "综合建议" : "预算内最快"],
        ].filter(([match]) => match).map(([, label]) => label);
        const state = labels[choice.ranking_status] || choice.ranking_status;
        text(card, "p", ["搜索", state, ...marks].join(" · "));
        if (choice.ranking_issue && point.issue !== choice.ranking_issue) text(card, "p", choice.ranking_issue, "notice");
        rawDetails(card, "查看选点规则与来源", choice);
    }
    if (point.leading_critical_ns) {
        const leading = operationLabels[point.leading_stage] || point.leading_stage;
        const scope = scopeLabels[point.leading_scope];
        const label = scope ? `${leading} · ${scope}` : leading;
        text(card, "p", `关键路径占时最多 · ${label} · ${seconds(point.leading_critical_ns)} 秒`, "muted");
    }
    if (point.source_environment !== scene.environment)
        text(card, "p", "基准的运行环境不同 · " + point.source_environment, "notice");

    if (point.host_peak_bytes != null || point.max_device_peak_bytes != null) {
        const memory = `预计峰值 · 主机 ${gib(point.host_peak_bytes)} GiB · 最大单卡 ${gib(point.max_device_peak_bytes)} GiB`;
        text(card, "p", memory + (point.memory_extrapolated ? "（含外推）" : ""));
    } else if (point.status === "predicted" && point.memory_status === "unavailable")
        text(card, "p", "缺少内存估计，请核对基准的模型布局和独立内存观测。", "muted");

    if (point.memory_comparison) {
        const details = text(card, "details", "");
        text(details, "summary", "主机与逐卡峰值对照");
        const domains = { host: "主机进程组", max_device: "最大单卡" };
        for (const item of point.memory_comparison) {
            const domain = domains[item.domain] || item.domain.replace("device_", "NPU ");
            const score = item.ape_percent == null ? "不可评分" : `误差 ${item.ape_percent.toFixed(2)}%`;
            text(details, "p", `${domain} · 预计 ${gib(item.predicted_bytes)} GiB · 实测 ${gib(item.observed_bytes)} GiB · ${score}`);
        }
    }

    if (point.time_extrapolated_queries)
        text(card, "p", `有 ${point.time_extrapolated_queries} 次耗时估计超出采样范围。`, "notice");
    if (point.source_binding_checked === false)
        text(card, "p", "缺少基准物理核分布，部署前需复核绑核。", "notice");
    prefetchNotice(card, point.rank_rejected_copies);
    if (point.measurement_issues?.length)
        text(card, "p", "实测条件不完整，保留耗时，不计精度。", "notice");
    text(card, "p", point.purpose, "muted");
    rawDetails(card, "运行依据与证据位置", point);
}

function browseScenarios(scenes, directory) {
    const list = $("pool-list");
    const filter = $("pool-filter");
    const scope = $("pool-scope");
    const origin = $("pool-origin");
    const size = 12;
    let page = 0;

    const bases = new Map();
    for (const scene of scenes)
        for (const point of scene.predictions)
            bases.set(
                point.manifest,
                [
                    scene.model,
                    scene.workload,
                    point.base,
                    point.source_environment,
                ].join(" · "),
            );

    origin.add(new Option("所有基准", ""));
    for (const [path, title] of bases) origin.add(new Option(title, path));

    async function load(scene, point, group) {
        const { request } = await api("/api/import", { path: point.request });
        if (!group) {
            const selected = request.targets.find(
                (row) => row.name === point.target,
            );
            if (!selected)
                throw new Error("当前请求已更改，请重新生成场景池。");
            request.targets = [selected];
        }

        request.base = { manifest: point.manifest };
        request.execution.output = `${directory}/work/${crypto.randomUUID()}`;
        fill(request);
        $("action").value = "predict";
        $("title").value = group
            ? scene.model + " · " + scene.workload
            : scene.name;
        message(
            `已载入 ${request.targets.length} 个目标。请核对来源、资源和预算后运行。`,
        );
        $("create-title").scrollIntoView();
    }

    function matches(point) {
        if (origin.value && origin.value !== point.manifest) return false;
        if (scope.value === "measured") return point.n > 0;
        if (scope.value === "unmeasured")
            return point.status === "predicted" && point.n === 0;
        if (scope.value === "unavailable") return point.status !== "predicted";
        return true;
    }

    function render() {
        const query = filter.value.trim().toLowerCase();
        const found = scenes.filter(
            (scene) =>
                (scope.value !== "sources" || scene.predictions.length > 1) &&
                scene.predictions.some(matches) &&
                (scene.name + " " + scene.environment)
                    .toLowerCase()
                    .includes(query),
        );
        const start = page * size;
        $("pool-count").textContent =
            `${found.length} 个目标 · 第 ${page + 1} / ${Math.max(1, Math.ceil(found.length / size))} 页`;
        $("pool-previous").disabled = page === 0;
        $("pool-next").disabled = start + size >= found.length;
        list.replaceChildren();

        for (const scene of found.slice(start, start + size)) {
            const card = document.createElement("details");
            text(card, "summary", scene.name);
            text(
                card,
                "p",
                scene.environment + " · 初始状态 " + scene.initial,
                "muted",
            );
            rawDetails(card, "部署与目标配置", {
                deployment: scene.deployment,
                configuration: scene.configuration,
            });
            for (const point of scene.predictions.filter(matches)) {
                showPoolResult(card, scene, point);
                const actions = document.createElement("div");
                actions.className = "actions";
                actions.append(
                    button("载入此目标", () => load(scene, point, false)),
                    button("载入同批配置", () => load(scene, point, true)),
                );
                card.append(actions);
            }
            list.append(card);
        }
    }

    for (const field of [filter, scope, origin])
        field.oninput = () => {
            page = 0;
            render();
        };
    $("pool-previous").onclick = () => {
        page--;
        render();
    };
    $("pool-next").onclick = () => {
        page++;
        render();
    };
    render();
}
