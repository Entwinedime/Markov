# Markov

Markov 用一份 base trace 解释执行依据，根据 target 配置生成工作与依赖，再绑定成本预测完整 HTTP 耗时。每个目标还可以查看服务内存峰值和影响最后一个响应的工作。
独立性能数据由另一条共享流程维护；预测不读取 target 实测。

```text
base trace → 源语义区域 → target 工作、依赖与条件程序 ─┐
独立性能采集 → SQLite → 离线成本模型 ────────────────┴→ 执行 → HTTP 预测
```

目前可对比两款 Qwen 的同机 TP／HiCache 配置，以及 KT＋DeepSeek 在单 NPU 下的 CPU 线程、池数与专家驻留。选定目标后可以检查哪些工作影响响应、每张卡和主机预计占用多少内存。适用条件和已知反例见[项目工作流](docs/workflow.md)。旧工程严格同成本对照未完成，相对旧实现的 10× 提速尚未证实。

## 怎样运行

宿主机使用 Python 3.10 或以上版本。若默认版本较早，可先设置 `export MARKOV_PYTHON=python3.11`，运行示例时也使用相同的解释器。先构建无需设备的 modeling 环境和程序。

```bash
docker build -t markov-modeling:ubuntu24.04 -f docker/modeling/Dockerfile .
scripts/build.sh Release
scripts/markov.sh plan --request configs/prediction.json
```

两款模型的跨 TP 示例 [Qwen3-8B](configs/qwen3_8b_prediction.json) 和 [Qwen3-32B](configs/qwen3_32b_prediction.json) 分别从 TP1、TP2 出发，可同时改变 TP 与 HiCache。[KT＋DeepSeek](configs/ktransformers_prediction.json) 使用单卡，主要调整 CPU 线程数、线程池和每层驻留的专家数。相对路径以请求文件所在目录为起点。

| 手头已有的资料 | 怎样提交 |
| --- | --- |
| 基准和性能库 | 指向 `base.manifest`、匹配的请求集和 `performance.database`。只想离线使用时移除 `performance.sampling_budget` 和 `execution.capture`。 |
| 性能库 | 填写 `base.configuration` 和 `execution.capture`，移除 `performance.sampling_budget`。只采集基准，其余配置离线预测。 |
| 首次部署 | 另给独立库位置和 `performance.sampling_budget`。整组目标共用补采，超出支持范围会列出缺项。内存估计还需要[独立峰值观测](docs/design/user_contract.md#为预测准备内存依据)。 |

采集需准备本机驱动、Docker、npu-smi、Linux flock 和适配的推理镜像。先核对 [SGLang 环境](docs/design/user_contract.md#sglang-输入分支观察) 或下文的 KT 部署步骤。把示例里的权重、专家文件、镜像、设备、输出目录和预算换成现场值，再运行 `plan`。预览会分别列出采集基准和补齐成本可能需要的卡数。Qwen 示例允许用到 8 张卡，实际需求取决于 TP 和已有数据。预览不占卡，设备空闲、权重完整性和服务能否装入仍要在运行时检查。

示例把任务输出放在 `data/runs/`，共享性能库放在 `data/performance/`，两个目录按需创建。已有性能库可在请求中指定位置。继续旧面板任务时，用 `--directory` 指向原目录。

本地浏览器面板使用同一条工作流，不需要安装前端依赖：

```bash
scripts/markov.sh panel --directory data/runs/panel --port 8765
```

打开 http://127.0.0.1:8765，可导入请求、调整目标与预算、预览准备、运行预测或搜索，以及停止、继续和导出。
同一目录会保留任务记录；关闭网页或重启面板服务不会重启正在运行的任务。
远程机器可通过同端口的 SSH 转发访问，服务本身只监听本机。

已有实验可以放进 [Markov 推理场景池](docs/design/user_contract.md#markov-推理场景池)。在留有验收数据的服务器上，从仓库根目录运行下面的命令即可浏览全部场景。新部署可以省略 `--pool`，直接导入自己的请求。

```bash
scripts/markov.sh panel --directory data/runs/panel \
  --pool data/delivery/catalog/pool.json
```

点“浏览场景”，搜索“独立会话切片”，可按是否实测、是否有多个基准等条件筛选。“载入此目标”和“载入同批配置”都会复用已选基准。先点“预览准备”，核对需要的设备和采集额度，再提交。正常预测不需要目标实测。场景池和权重只保留在本机。

现场交付文件从 `data/delivery/` 打开。历史实验按基线、分析、搜索和验收归入 `data/archive/`。场景池仍会读取归档中的请求和采集文件，请一并保留。旧脚本中的实验目录可按本机 `data/archive/paths.json` 更新。

同一个请求可以采集 base 并预测，重复运行会复用相同输入的 base。

```bash
scripts/markov.sh predict --request /path/to/request.json
```

请求提供 deployment、workload、base、targets、performance.database（或显式 performance.models），以及 execution.output 和
execution.kernel_cache_initial_state（empty 或 prepared）。结果在 output/prediction/report.json，
包含完整正式 HTTP、逐请求耗时、后台完成、缺口、成本来源、近似、图规模和运行开销。
打开输出目录里的 `prediction/report.json`，或在面板选择一个配置。`formal_http_sec` 是整批正式请求的预计秒数。`memory` 按主机和逻辑卡列出服务峰值，`bottlenecks` 列出关键路径上耗时最多的阶段、最长一段及其前驱。面板与导出都保留缺项和外推说明。没有独立内存依据时仍可看时间。诊断开关及复核方法见[单个目标报告](docs/design/user_contract.md#单个配置的时间内存与关键路径)。

同次 predict 只解释一次 source；每个 target 独立维护缓存和执行状态。重跑命令可复用采集，但仍要重新解释来源，不等于跨任务常驻缓存。
SGLang 普通预测解释语义 probe 与客户端记录；示例声明 execution.capture.detail="semantic"，只采这些记录；省略 detail 时使用 diagnostic，另保留 profiler/native-hook 用于原始图诊断。
语义采集没有完整源图回放资格；两种模式的实际精度与开销分别验证。可选 capture.cpu_set 固定采集进程的 CPU 放置。
预测容器只挂载指定程序、base、模型和输出，不挂载整个仓库、真实设备或正常评分数据。

首次建立性能库时，声明 performance.database、performance.sampling_budget 和 execution.capture。
流程先使用现有模型，按整组缺少的工作生成小型独立采样，维护模型后继续预测；不会采集 target trace 或按误差补参数。
自动准备更新本轮缺口，并复用同次采集补入尚缺或确实扩大覆盖范围的相关响应；已覆盖且无关的成本继续使用已有选择。
当前自动采样覆盖 SGLang/Ascend 串行区域响应、批量备份、整批回载及消费控制、失败回载控制、文件预取控制/查询及 buffered 读写 worker。
文件预取保留发起返回、最终检查、停止快照和接受完成的边界；后台可在检查期间继续发布，停止后固定接受页数。
文件 worker 与查询补采只观察后台调用，保留正常前台轮询，不插入计算区域的 NPU 事件探针。
这些闭合响应与等待回合使用独立采样，其他前台控制和竞争仍有近似，不能据此认证策略排名。
采样与 base 分别累计预算；中断后重跑同一命令会接管原容器、保留用量，完成任务直接复用。

平台维护者也可显式维护独立数据：

```bash
scripts/markov.sh capture --request /path/to/base_request.json
scripts/markov.sh calibrate --request /path/to/independent_calibration_request.json
scripts/markov.sh maintain --request /path/to/maintenance.json
```

capture 用 base.configuration、实际推理镜像、设备与累计预算采集，返回 manifest；
calibrate 用另一个小型 workload 记录语义区域，不开 profiler 或 snapshot；maintain 显式导入、选择训练并发布库中的现行模型。
predict 从数据库导出本组的只读选择，用户无需手拼模型文件；未选中的历史记录不会自动参加训练。
正常对照单独运行 measure，关闭 profiler 与 Markov 探针；它只用于独立评价，不用于预测或训练。
要准备峰值预测，另取小型独立请求，设置 `execution.capture.observe_memory=true` 后运行 `calibrate`，通过 `maintain` 只导入观测。计时校准保持关闭。详细步骤见[准备内存依据](docs/design/user_contract.md#为预测准备内存依据)。
核对实际占用时在 `measure` 请求里打开同一开关，用新目录单独采集。正常计时使用关闭开关的测量。
同一正式窗口的主机进程组和每张卡的峰值见 [外部观测说明](docs/design/user_contract.md#推理服务内存观测)。默认关闭。
[批量实验示例](examples/hicache_matrix/README.md)演示了如何在同一组请求上交叉比较配置，重用采集并保留失败与成本缺项。
有限候选用 `scripts/markov.sh search --request /path/to/search.json`，在同一批正式请求上比较。
[HiCache 搜索例子](examples/hicache_search/README.md)负责组合参数与独立正常确认；回访和低复用场景已运行有限实例，完整精度与真实全空间排名仍未认证。

KT 可以从一份可用的预测请求生成线程、池数和驻留专家的组合。先检查机器上真正生效的默认值和资源上限。下例对照为 128 线程、8 池、每层 32 个驻留专家，要求主机正式峰值不超过 320 GiB、单卡不超过 60 GiB。生成器保留原基准、性能库与采集预算，替换目标，写入新目录。

```bash
PYTHONPATH=python python3 examples/serving/kt_search.py \
  --request /path/to/kt-request.json --output data/runs/kt-selection --baseline 128 8 32
scripts/markov.sh search --request data/runs/kt-selection/search.json
```

在面板导入生成的 `search.json` 也可操作。先看 `search/report.json` 的 `selected` 了解满足约束的最短时间方案，再看 `thread_only` 和 `recommended`。要严格按最短时间选择，将 `time_tolerance` 设为 0。资源预留、服务峰值、KV 容量和启动检查的用法见[有限资源搜索](docs/design/user_contract.md#有限资源搜索)。

## 已验证范围与限制

当前实际输入包括 Qwen3-32B/BF16/TP2、4、8 和 Qwen3-8B/BF16/TP1、2、4、8，各用自己的 base 和独立成本；平台为 Ascend 910B3、SGLang eager/FIA，串行固定输出。32B/TP1 的权重下界超过原生可用设备总容量，已安全排除。

2026-12-21 在指定的八卡 910B3 服务器上，用未参与开发的 ShareGPT 会话切片核对了 18 个目标。每个目标两次正常计时，另外单独观察一次内存。23 条独立预测的整批 HTTP 误差均低于 10%，WAPE 为 3.183%，最大误差为 8.054%。主机、各卡和最大单卡共 101 项峰值对照均在采样值的 15% 以内。采样可能漏掉短峰，部署时还要给启动留余量。

**选配置时要保留默认方案作对照。** 18 条跨配置预测中，13 条判断对了快慢方向。KT 混合长度请求上，主基准预计把每层驻留专家从 32 个减到 24 个能快 5.46%，实测平均慢了 1.97%。建议维持默认的 128 线程、8 池、32 驻留。整个场景池有 545 条可评分的预测，其中 3 条 KT 记录仍超过 15%。只有预测的候选不能计入精度。

本机可直接打开 `data/delivery/report.html` 查看逐项误差、配置收益和预测开销。可携带的报告及脱敏表格在同目录的 `Markov-910B3-evidence.zip`，两者均不随 Git 分发。

预测需使用与 base 一致的输入、ignore_eos 和输出数量。文本使用采集时记录的实际 token，不在预测容器加载 tokenizer。
需要在准备结束后清空后台工作时，workload 设置 drain_before_formal=true；SGLang 以轻量状态等待 HiCache 空闲，预测保留同一控制语义。
目标可声明页大小、设备容量和 HiCache 策略等受支持设置；有规则不等于成本覆盖，域外工作明确停止。
CPU 返回、流进度和结果可读分别保留；gap、未归属控制、Prefill/Decode 不从完整 HTTP 中扣除。
首次使用条件、源控制残余与竞争仍有近似，执行成功不表示结构完整或正常精度已验收。

细粒度诊断按需运行，不是普通预测的必经步骤：

```bash
MARKOV_MODELING_MEMORY=8g scripts/run.sh modeling -- \
  build/modeling/Release/markov_core source /path/to/profile_manifest.json /path/to/source_report.json
```

原生页几何/缓存子链用 page-work，独立模型查询用 costs；字段和范围见用户合同。
可选 execution.node_scale 按已绑定工作的名字做成本敏感性分析，默认关闭，不代表真实硬件提速。
显式诊断运行 `scripts/markov.sh replay --request /path/to/replay.json`，可选源图，或打开 execution.record_graph 后保存的目标执行图。
回放可替换明确节点成本、缩放已有工作；它固定已有路径，不重新选择时间分支，也不自动匹配 target 真实成本。
独立目标诊断用 `scripts/markov.sh evaluate --request configs/target_evaluation.json`，需要已记录的预测图和另采的 target manifest。
SGLang target 采集加 `--record-regions`；评价器单独编译，不进入预测/训练流程。
报告列出真实成本替换范围、未对应工作和可观察的 CPU 顺序；带 profiler 的回放不能代替正常精度。
HiCache 只属于 SGLang。KTransformers 的 DeepSeek-V4-Flash 部署使用 SGLang 服务与 KT-Kernel CPU 专家；正式入口通过 framework=ktransformers 选择适配器，共用设备任务、性能库及执行器。输入示例为 [ktransformers_prediction.json](configs/ktransformers_prediction.json)，先修改模型、GGUF、设备和资源。当前语义预测限定单 NPU eager、无调度重叠、无 radix 复用及固定输出；CPU／池／专家变化使用共享独立完整前向响应，目标沿用 base 路由。实际路由可能漂移，内存预留也不保证目标峰值；原生 NPU graph 尚未覆盖。保存的预测路径可静态回放，语义来源不具备详细原始图回放资格；没有完整前向结束边界的旧 KT 来源需要用当前探针重新采集。

新 KT base 会自动记录逐 NUMA 绑核需要的物理核与允许 CPU，目标必须满足原生本地放置规则，不能只看线程总数。不可行点保留原因并从推荐排除。旧来源缺拓扑时仍可条件预测，但不能据此认证新资源放置；可用原来的 base.configuration 请求重新 capture，并使用返回的新 manifest。显式 base.manifest 始终指向所指定的那份来源。

### DeepSeek-V4-Flash 单 NPU 运行

此部署使用 910B3 单卡、CANN 9 和 CPU 专家；按当前权重清单及单层转换大小估算，准备 W8A8、官方 checkpoint 与全部 GGUF 需要约 600 GB（560 GiB）空间，另留构建和临时文件余量。本机 910B3、驱动 25.3.rc1 上模型加载、非空生成和同配置复启已通过。权重下载直接访问 ModelScope，不使用代理；连接失败时保留 `.part` 文件，可用同一命令续传。

先将 `DSV4_HOST_MODELS` 改成有足够空间的绝对路径，获取固定版本的文件清单和权重：

```bash
DSV4_HOST_MODELS=/absolute/path/to/models
mkdir -p "$DSV4_HOST_MODELS"
curl -q --noproxy '*' -fsSL 'https://www.modelscope.cn/api/v1/models/sgl-npu/DeepSeek-V4-Flash-W8A8/repo/files?Revision=6f4a67e00656c0c8410fcf7ec670bb3f304a0125&Recursive=true' -o "$DSV4_HOST_MODELS/w8a8-files.json"
python3 scripts/download_dsv4_weights.py sgl-npu/DeepSeek-V4-Flash-W8A8 6f4a67e00656c0c8410fcf7ec670bb3f304a0125 "$DSV4_HOST_MODELS/w8a8-files.json" "$DSV4_HOST_MODELS/DeepSeek-V4-Flash-W8A8"

# 若已有经核验的 43 层 GGUF，可跳过原始 checkpoint 的下载和后面的 gguf 转换。
curl -q --noproxy '*' -fsSL 'https://www.modelscope.cn/api/v1/models/deepseek-ai/DeepSeek-V4-Flash/repo/files?Revision=4e9bb2457e147f6ebfe2a46f3df047dc9869e224&Recursive=true' -o "$DSV4_HOST_MODELS/native-files.json"
python3 scripts/download_dsv4_weights.py deepseek-ai/DeepSeek-V4-Flash 4e9bb2457e147f6ebfe2a46f3df047dc9869e224 "$DSV4_HOST_MODELS/native-files.json" "$DSV4_HOST_MODELS/DeepSeek-V4-Flash"
```

下载器按清单逐文件校验大小和 SHA-256。以下启动参数对应本次 192 核、8 NUMA、约 501 GiB 内存的机器；其他机器须按可用资源调整 CPU 集、内存和专家线程数。选择空闲物理设备并保证设备任务串行，容器内该设备为逻辑 0：

```bash
docker build -t markov-ktransformers:dsv4 -f docker/ktransformers/Dockerfile .
docker run -d --name markov-dsv4 --runtime ascend --network host --ipc host \
  --cpuset-cpus 0-15,24-191 --memory 384g --memory-swap 384g \
  --ulimit memlock=-1 --ulimit stack=67108864 -e ASCEND_VISIBLE_DEVICES=0 \
  --env-file configs/ktransformers.env.example -e DSV4_HOST=127.0.0.1 \
  -e DSV4_CPUINFER=64 -e DSV4_THREADPOOL_COUNT=8 \
  --mount type=bind,source=/usr/local/Ascend/driver,target=/usr/local/Ascend/driver,readonly \
  --mount "type=bind,source=$DSV4_HOST_MODELS,target=/models" \
  markov-ktransformers:dsv4 sleep infinity
docker exec markov-dsv4 bash /opt/dsv4/ktransformers/kt-kernel/tools/ascend_dsv4/setup.sh gguf
docker exec markov-dsv4 bash /opt/dsv4/ktransformers/kt-kernel/tools/ascend_dsv4/setup.sh check
docker exec markov-dsv4 bash /opt/dsv4/ktransformers/kt-kernel/tools/ascend_dsv4/serve.sh
timeout 3600 bash -c 'until curl -sf --max-time 5 --noproxy "*" http://127.0.0.1:18080/health >/dev/null; do sleep 30; done'
docker exec markov-dsv4 bash /opt/dsv4/ktransformers/kt-kernel/tools/ascend_dsv4/verify.sh
```

`setup.sh check` 须先返回 `PREFLIGHT OK`，服务日志在模型目录的 `dsv4-logs/serve.log`。验证后可通过本机 `http://127.0.0.1:18080/v1/chat/completions` 调用，停止容器使用 `docker stop markov-dsv4`。已有可核验的 43 层 GGUF 时，可将其放在模型目录的 `cache/`，避免重复转换。

## 文档与目录

- [架构](docs/design/architecture.md)、[用户合同](docs/design/user_contract.md)、[成本与数据库](docs/design/cost_models.md)
- [验证口径](docs/design/validation.md)、[工程约束](docs/design/engineering_constraints.md)
- [项目工作流与重建结果](docs/workflow.md)

Python 的 workflow 组织正式任务，artifacts 定义输入，adapters 处理框架/runtime 差异；
C++ 的 trace_graph 维护源依据、目标规则、成本查询与共同执行器。scripts 保持薄入口，examples 承担研究案例。
C++ 头源在同职责目录，src 为 include 根；原生 SDK 桥在推理 Docker 编译，核心在 modeling Docker 编译。

本项目独立构建、采集和维护性能库。`deprecated` 仅供历史对照。权重、原始会话、部署凭据、`data` 和 `build` 均不随源码交付。
