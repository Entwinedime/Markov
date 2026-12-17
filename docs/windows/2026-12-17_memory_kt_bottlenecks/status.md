# 内存占用、KT 精度与瓶颈识别 · 当前状态

更新日期为 2026-12-17。**阶段一已完成限定范围验证，待分层交付。** 起点为 `rebuild` 的 `f0ca7c5`。工作区原有 `stage3-docs/` 未改动。三名专项代理分管外部内存观测、KT 前向估计、关键路径，主代理统一启动设备和验证。

## 当前能确认什么

- M 已完成 [Qwen](../../../data/memory_kt_bottlenecks_20261217/stage_a/dev/qwen8b/abba.json) 和 [KT](../../../data/memory_kt_bottlenecks_20261217/stage_a/dev/kt/abba.json) 的外部观测。两组开启观测增加的时间均大于关闭时的重复差。时间训练和正式计时关闭观测。主机按服务进程组 PSS、设备按归属进程分别比较。首次加载和排空的短峰仍可能漏掉。
- K 已[重算 40 个历史格](../../../data/memory_kt_bottlenecks_20261217/stage_a/kt/audit.json)，5 格误差 ≥10%。仅按线程数平均分摊工作会忽略同层最热专家。相同配置的不同请求可能反向偏差，尚未选定新模型。原搜索 36 项复跑仍为 27 项预测、9 项资源拒绝。
- B 已[核对两张真实执行图](../../../data/memory_kt_bottlenecks_20261217/stage_a/bottlenecks/historical_graph_checks.json)，正式回放逐节点一致。尚未证明具体改动的收益。旧 [110、315、12 格](../../../data/memory_kt_bottlenecks_20261217/stage_a/reference/historical_eligibility.json) 仅作已见对照。

## 从哪里继续

1. 确认阶段一远端提交，按[共享采样清单](../../../data/memory_kt_bottlenecks_20261217/inputs/stage_b_budget.json)串行执行。先测 KT 固定 8 池、32 驻留时的线程变化，再独立观测两档驻留、两款 Qwen 的四种部署和一项主机池变化。使用相同独立材料重新拟合原式与候选式，按整套资源、整条输入分别留出。终验材料不参与选型。
2. 第二阶段接通成本库、逐目标峰值、关键路径、回放、普通命令和面板。统一构建后比较关闭、摘要、全图，以及一组 KT 驻留和一组 SGLang 配置变化。阶段交接完成后再采集[四份新来源](../../../data/memory_kt_bottlenecks_20261217/inputs/scenarios/index.json)，保存旧新预测和干预判断，最后测 22 个正常窗口及 14 个内存窗口。
3. [阶段一用量](../../../data/memory_kt_bottlenecks_20261217/stage_a/consumption.json) 含 1 次环境失败。现有累计上限为 6 次 base、10 次共享独立采样、48 次正常和诊断，共 64 次。设备严格串行。KT 时间目标每格 APE <10%，逐域内存暂按 ≤15% 对照，不宣称已通过外部验收。
