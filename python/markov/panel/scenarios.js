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
                const result =
                    point.predicted_sec == null
                        ? (labels[point.status] || point.status) +
                          " · " +
                          (point.issue || "无可用估计")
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
                text(card, "p", point.purpose, "muted");
                if (point.source_binding_checked === false)
                    text(
                        card,
                        "p",
                        "基准缺少物理核分布，无法确认目标绑核是否可行。",
                        "error",
                    );
                rawDetails(card, "运行依据与证据位置", point);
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
