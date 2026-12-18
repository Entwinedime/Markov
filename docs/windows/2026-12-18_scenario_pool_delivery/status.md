# Markov 推理场景池 · 当前状态

2026-12-19。**阶段一交付于 `374077b`，阶段二已复核，待推送。** 本机八卡 910B3 已由用户指定为现场验收机器。起点 `7a708a1`，筹备 `6b6d69d`，场景与评分 `5a10c7f`，面板 `26c917f`。其他人的 `stage3-docs/` 保持原样。

## 阶段一起点

- [修正前目录](../../../data/scenario_pool_20261218/baseline/pool.json)有 39 组请求、89 份实际来源、11,061 个目标、11,344 个来源与目标组合。以 `scripts/markov.sh panel --pool data/scenario_pool_20261218/baseline/pool.json` 浏览。修正前的 5,459 项未配对长扫描采用当时留档。
- [时间](../../../data/scenario_pool_20261218/baseline/summary.csv)覆盖 297 个有实测的目标、523 条配对。其中 522 条可算误差。83 条同配置 WAPE 6.269%、P90 6.424%，439 条跨配置 WAPE 7.278%、P90 6.746%。11 条达到或超过 10%，4 条超过 15%。KT 一份来源缺物理核信息，128 线程 / 2 池预测 92.469 秒，历史运行 1,033.643 秒，保留反例。另有一条 576 token 的容量拒绝，已核实生成被截断。
- [内存](../../../data/scenario_pool_20261218/baseline/memory.csv)为 14 个目标的 20 份来源对照，不能重复计实测。其余缺测不作通过。完整[场景登记](../../../data/scenario_pool_20261218/index.json)、[来源追溯](../../../data/scenario_pool_20261218/inventory/evidence.csv)和[清理结果](../../../data/scenario_pool_20261218/inventory/retention.json)留在本地。已压缩释放 126.15 GiB。

## 阶段二 · 计时和内存已核对

[可比结果](../../../data/scenario_pool_20261218/corrected/comparison/numbers.json)仍为同一批 522 条。83 条同配置都低于 10%，WAPE 6.161%、P90 6.424%。439 条跨配置有 436 条低于 10%，WAPE 6.994%、P90 5.578%。两款 Qwen 的 466 条均达标，但 8B 同配置的 12 条 WAPE 从 2.985% 升至 3.562%。KT 有三条超过 15%，两池一条实测绑核失败，八池两条仅凭请求和资源无法解释全部波动。576 token 的反例实际生成 0 个、要求 4 个，保留原值不评分。

[工作量与偏差](../../../data/scenario_pool_20261218/corrected/comparison/work.html)可按输入、预填充、输出、时长查看。20 份主机对照最大误差 4.971%，48 个逐卡对照最大 0.358%。66 个内存变化对照中 48 个方向正确，8 个均无变化，10 个未分辨，不能据此精确承诺可释放容量。

## 从哪里继续

现场资料在 `data/scenario_pool_20261218/`。[开发复核](../../../data/scenario_pool_20261218/corrected/assessment.md)和[修正后场景池](../../../data/scenario_pool_20261218/corrected/catalog/pool.json)已齐，170 批、11,341 次实际求值。按观测环境展开后，11,344 条中有完整耗时 11,259 条，70 条设备页不足、14 条资源不满足、1 条缺少成本。每批都在一小时内返回，157 批候选全部算出。438 条有内存估计，其余不能承诺峰值。阶段三从已交付的预测器、有效基准和独立库开始，先确认 KT 默认值、同资源候选与推荐规则。

本阶段设备任务均已结束。[独立的调用耗时对照](../../../data/scenario_pool_20261218/correction/holdout_returns.json)中，8B 四卡的 105 次生成 WAPE 从 5.778% 变为 3.459%，32B 八卡的 104 次从 20.250% 变为 7.862%。这是调用返回时间，不是整批误差。

[内存补采对照](../../../data/scenario_pool_20261218/correction/qualified/effect.json)复跑 28 批 329 条，8B TP1、8B TP8、32B TP4 分别新增 51、43、43 项内存估计，时间及执行路径不变，尚无新增内存精度证据。两款 Qwen 各支持档位的性能库在 `correction/qualified/`，KT 在 `correction/performance/kt.sqlite`，独立导出对应在 `correction/allocation_exports.json`。原生累计 17 次含两次临时页空间超限。共享含技术重试 15 次、107 请求、109,053 输入、1,339 输出、4,275 秒含处理，实际保留约 58 MiB。待用的额度为一次共享、三次技术重试及完整的独立验收预算。
