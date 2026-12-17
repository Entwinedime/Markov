# 内存占用、KT 精度与瓶颈识别 · 当前状态

更新于 2026-12-17。**阶段二完成开发验证，正在分层交付。** 当前分支 `rebuild`，上一阶段已推送 `144753b`。原有 `stage3-docs/` 未改动。

## 当前资格

- 已通过两个框架的独立校准、正式预测、搜索及面板核对。[八卡复查](../../../data/memory_kt_bottlenecks_20261217/stage_b/calibration/memory/qwen32b/tp8_observer_check/calibration/captures/1/memory_observation.json)正式期主机 3 轮完整，首个正式请求仍未覆盖。内存峰值不用于保证启动安全。
- KT 七组干净校准共 38 个正式请求，整套资源留出前向 WAPE 8.77% → 2.15%，整条输入留出 4.91% → 2.25%。只能作为开发证据。小幅 Decode 差异、单改池数的收益仍不确定。
- [两框架路径核对](../../../data/memory_kt_bottlenecks_20261217/stage_b/bottlenecks/audit.json)与原成本回放一致。模拟缩短后台工作未必加快 HTTP。配置干预待正常实测。

## 从哪里继续

1. 核对阶段二远端提交。固定本轮输入、[独立模型](../../../data/memory_kt_bottlenecks_20261217/stage_b/performance/review.json)和规则，复算 [437 格历史](../../../data/memory_kt_bottlenecks_20261217/stage_a/reference/historical_eligibility.json)，从[四个新来源](../../../data/memory_kt_bottlenecks_20261217/inputs/scenarios/index.json)预测 20 格。先保存旧新结果和干预判断，再启动 22 次干净测量、14 次内存观察。
2. [已用预算](../../../data/memory_kt_bottlenecks_20261217/consumption.json)含 10 次正常及诊断、11 次独立采集。共享采样结束。上限 6 次 base、48 次正常及诊断，总计 65 次。设备严格串行。
3. KT 逐格 APE <10%，内存逐域 ≤15%，另报时间 ≤15% 的比例。保留失败、反向、不可区分及缺项。未见请求的三项验收均待执行。
