# PIPE-EXP-00　普通硬件并行与真实路由瓶颈诊断

2026 年 12 月 29 日　｜　run01　｜　提交研究者审核

**两项 SYS-EXP 冻结已完成。普通双片并行能消除一部分软件串行，但 K2、K4、K6 的 Prefill 仍有 95% 以上时间花在 EXP 核心。Decode 的重点则是 GPU 热专家和 ATT。当前证据不足以批准通用并发时序、流水线机制设计或正式性能评估。**

本报告的整批计时均为 **EXPLORATORY_CONDITIONAL_MODEL_RESULT**。真实数据指已有的请求、路由与派发记录。所有时间均来自仿真或已有 GPU 算子表与假设的组合。没有硬件整机实测、正式论文加速比或跨请求流水线实现。

## 1　准入结论

|验收项|结论|范围与理由|
|---|---|---|
|SYS_EXP_FUNCTIONAL_BASE_FROZEN|GO|研究者批准，完整性、端口、容量和原地址已复核|
|STRICT_BLOCKING_EXPLORATORY_BASE_FROZEN|GO|限定 run03 六批、严格阻塞、单信用、每次排空|
|NATIVE_HARDWARE_PARALLELISM_VALIDATED|CONDITIONAL_GO|同栈不同通道双 EXP、独立栈双 EXP 和双 ATT 有证据，同片与异构共享域有限制|
|CONCURRENT_TIMING_MODEL_READINESS|NO_GO|内部完成先后、等待、开放行与逐 Bank 排队不可靠|
|B1_NON_PIPELINED_BASELINE_READINESS|CONDITIONAL_GO|只接受同类最多双片、入口串行、全组汇合、按序回收的局部验证范围|
|REAL_SYSTEM_BOTTLENECK_IDENTIFIED|CONDITIONAL_GO|六批真实路由下的模型诊断，未验证实际芯片瓶颈|
|PIPELINE_OPPORTUNITY_VALIDATED|NO_GO|数学上独立的请求存在，原图没有已就绪的 ATT–EXP 对，重叠收益未证实|
|PIPE_EXP_MECHANISM_DESIGN_READINESS|NO_GO|尚缺可发射性、可信争用和足够收益的证据|
|FORMAL_PERFORMANCE_READINESS|NO_GO|GPU、通信、芯片与完整数值验证仍缺证据|

[冻结报告](../../../freezes/Hetero-PIM-Base-v1/SYS-EXP-FINAL_report.md)和[范围](../../../freezes/Hetero-PIM-Base-v1/freeze_scope.md)独立登记研究者授权。Architecture B、EventEngine、AttAcc modified Ramulator2 HBM3-PIM、六栈各 4 Normal / 2 ATT / 2 EXP、BF16 Qwen3-30B-A3B、A100-SXM4-80GB Mode A、每层 96 Hot / 32 Cold 均保留。ATT-EXP-06 / Layout D / Extended-M6 和 Balanced G4 / Layout B / L32 / 原 E3 与 Gate、Up、Down 未改变。每类 96 个端点，每片 EXP 16 KiB、ATT 36 KiB，片负载 512 B。总增量 4.875 MiB。三档面积与容量代理仅为架构证据，未经电路或版图签核。B1 未纳入冻结。

## 2　B0 如何形成串行，B1 放开了什么

[原图审计](b0_serialization_audit.csv)覆盖 276,213 个图节点。每步图按相邻节点连边。Clock 还把每个事件绑定到全局 serial，State 的 port_free 推进到整个事务末尾，原生 Stacks.complete 也会推进所有栈。六批合计 1,165,083 个计时事务首尾连续，峰值一片。独立栈、ATT 与 EXP 片的串行主要来自软件顺序。端点本身按栈和片索引，信用没有跨片共享。原生任务管理器对 ECG 分队列，四个 Bank 内部可并行供数和计算，但共享 Fabric，单片仅一份活动输入、输出和信用，不能同时接收两个外部行。原 ATT 切换前必须排空并保存。详见[串行来源](artificial_serialization_inventory.csv)和[物理约束](hardware_parallelism_constraints.json)。

本轮 B1 为 **Resource-Constrained Non-Pipelined Baseline**。我选用保守的固定双片汇合，以隔离没有通过验证的争用与次序。没有采用 B1-HC。完整执行保留层、阶段、生成步屏障，先完成 Hot 再进入 Cold。没有跨请求异构流水。GPU 的算子、形状、价格和次数保持一致。

1. ATT 按原请求顺序进入对应片的 FIFO。EXP 在 Router 和 Gather 完成后按 E3 分到原片，保持片内专家和行顺序。每层 Prefill 实际仅两个 EXP 片。每片至多一个活动行或 Context。
2. 冷组的整组转换空间只取自原 Normal 的 cold FP16 contiguous。两个队首分别从低、高地址使用，合计放不下时只准可容纳的组继续，已入组保留至其最后一行返回。相同专家不做跨行复用。结果按原派发偏移归位，所有专家返回后才 Scatter 和 Combine。检查过各步真实 Router 权重位、请求索引、Token、Top-8 槽和 E3。每组输入区间见各批 buffers.csv。
3. 所有片共用 GPU 外部口。每轮按序接收入站片并完成 RX 服务，按时钟对齐后，仅不同物理通道或栈的同类核心允许同时启动。全组完成后按固定顺序回传。没有根据预测的内部完成名次提前发射。B3 按完整 512 B 服务合并，线侧另计 32 B 头。端点协议回放检查有界传输和回收，标签不代表真实张量。时序信用从 grant 保留到 release。
4. EventEngine 决定全部调度时刻。按步保存前一屏障时间和各通道状态，下一步的起始时钟锚点不再计价。原串行 L3 的局部服务系数只在隔离域使用，跨域组合另经原生比对。禁止把这一组合外推到任意重叠和异步回收。

## 3　原生验证与限制

A–J 各有正常、冲突、晚确认三种检查。原生详细和快速后端对照 142 个事务，快速后端与带观察点版本对照 288 个。两个 EXP 片的原始闭环请求在同栈单域联合重放，主矩阵 21,233,664 个返回逐一吻合。跨栈 EXP 仅为独立物理刺激，双 ATT 采用真实不同请求和栈。F 只证明混合本地请求可仲裁。禁止由此推断同通道双 PU 可并行。G、H 的隔离压力触发了回压，最大共享 GPU 口排队 409.108 ns、控制器试验 175.332 ns。均为假设服务下的模拟值。

[误差报告](concurrent_model_error_report.md)分开列出 288 个接口训练事务和 1,392 个留出事务。核心平均误差 1.495%，P95 为 3.061%。696 个独立验证轮次的屏障用时平均误差 0.786%，P95 为 1.572%，外部回收次序完全一致。追加 43 行前缀的逐任务加权屏障误差均值 0.594%。样本以页为主，重复形状较多，未逐命令验证整批。

**关键反例**　留出的 32 对 EXP 中 16 对原生并列被模型拆开，8 对先后颠倒，8 对保持。支路汇合等待的绝对误差和达到原生等待的 139.46%。模型不能判断谁可以提前抢占资源。每轮只在两个分支都结束时推进，故可单独检验 B1 汇合时长。此限制也适用于所有图中的资源占用估计。

[原生 30 格矩阵](native_concurrency_validation.json) · [时序与资源逐项比较](concurrent_model_validation.csv) · [逐轮](wave_validation.csv) · [队列](competition_validation.csv) · [原生时序图](figures/01.png) · [误差图](figures/03.png) · [端口图](figures/09.png)

## 4　完整公平对照

先执行每批第 0 层 Prefill 和首个 Decode 局部测试，再从头运行完整 48 层与 15 个后续生成步。B0 复用核验过的 run03 原始区间。B1 使用相同的 u10_b200、B3 reference 和原物理部署。TTFT 含首次采样，TPOT 为后续 15 步均值，吞吐按 16×请求数除以总秒数。下表各列顺序均为 B0 → B1。仅代表普通硬件并行的条件模型对照。

|批次|请求数 × 输入长度|TTFT ms|TPOT ms|端到端 ms|输出 token/s|
|---|---|---:|---:|---:|---:|
|K1-00|1 × 512|2743.74 → 1978.69|92.22 → 92.06|4127.01 → 3359.64|3.877 → 4.762|
|K2-00|1 × 2048|47012.84 → 40864.39|134.90 → 133.35|49036.31 → 42864.62|0.326 → 0.373|
|K3-00|4 × 512|10442.36 → 6663.64|214.00 → 187.12|13652.37 → 9470.43|4.688 → 6.758|
|K4-00|4 × 2048|63000.66 → 43463.33|374.33 → 274.49|68615.64 → 47580.73|0.933 → 1.345|
|K5-00|8 × 512|20463.87 → 13225.34|322.01 → 268.14|25293.99 → 17247.47|5.060 → 7.421|
|K6-00|8 × 2048|142275.85 → 80584.51|620.05 → 421.95|151576.59 → 86913.79|0.844 → 1.473|

[单层检查](layer_comparison.csv)保留独立起点和全批相位差异。[完整逐步表](b0_b1_comparison.csv)含每步时延、通信、GPU 等待和资源利用。每类片利用率按核心服务和除以 96 片全程，ECG 以 384 个可配置组的占用计，端点以 192 个信用计。K6 B1 的 EXP 片、ATT 片、ECG 占用率分别约 1.657%、0.086%、0.414%。全局平均低的原因包括层序和固定映射，不能直接折算成加速空间。

所有批次已发传输排队和已授信后的二次信用申请均为零。按需发射会把等待留在前驱或队首。K6 B1 的次片入站等待累计 468.89 ms，与首片服务重叠。GPU 等待冷行 78,158.68 ms，含冷行收发和端点服务。GPU 执行 4,501.05 ms，线侧 701.25 ms，端点独占 925.11 ms。上述等待不可再加进总时延。全批发送量与 B0 相同，合计 13,290,002,688 B。

![两种基线的耗时组成](figures/06.png)

## 5　供数、串行与真实路由的相对贡献

**单行**　在隔离副本增加只读周期计数，8 条原生行与 Detailed 起止、回执、末行和资源计数一致。排除 2 条晚确认刺激，余下 6 行平均 385.856 µs。其中至少一个 Bank 执行 MAC 的时段为 229.158 µs，约 59.39%。无 MAC 且仍有 Bank 等待权重的时段为 156.139 µs，约 40.47%。其他时段 0.559 µs。MAC 活动期间约 229.118 µs 还有别的 Bank 等权重。按这一优先级互斥计数，不能据此单独预测取消供数等待后的收益。每行 Gate、Up、Down 各 98,304 个 Bank 活动周期，共 4,718,592 MAC。原生统计和 L3 整批估计分开保存。

**多行**　每行 294,912 次 32 B 权重返回，合计 9 MiB。L32 忙碌和 MAC 忙碌均为各 Bank 累加值，不能与端到端时间相加。K6 Prefill 有 356,079 行，累计读取 3,360,383,041,536 B。按每一层每个组首次读取单列，其余重复访问 3,346,717,999,104 B。原 PU 未在 Token 间保留整套权重。该统计没有假设重复量可以免费消除。

**串行**　K6 Prefill 的 EXP 核心在 B0 占 138.119 秒。B1 各片服务和为 138.098 秒，其中 61.020 秒同时执行，核心关键路径仍有 77.078 秒。相位改变另贡献约 0.021 秒差异。原 E3 下最忙片行数按层累计 198,505，B1 恰需 198,505 轮。K2 的同一行数下界为 89,504 轮，实际 102,247 轮，整组转换容量与固定 FIFO 留下 12,743 轮差额。下界忽略通信和服务差异，不能作为可实现时长。B1 并非硬件并行上限。

[周期探针](native_cycle_decomposition.csv) · [全批行服务](cold_expert_service_breakdown.csv) · [逐专家读量](cold_groups.csv) · [重复读取](weight_traffic_analysis.csv) · [串行归因](serialization_attribution.csv) · [容量](bounded_buffers.csv) · [阶段偏斜](stage_imbalance_statistics.csv) · [片分布](figures/08.png) · [并行度](figures/02.png)

![原生周期和整批冷行](figures/04.png)

## 6　分阶段判断和流水线动机

[Prefill](prefill_critical_path.csv) 的 EXP 核心占比按 K1–K6 依次为 63.88%、97.06%、86.77%、95.55%、91.25%、95.65%。[Decode](decode_critical_path.csv) 的 K6 冷行仅 311 条，EXP 核心占 1.69%。15 步合计 6,329.28 ms，其中 ATT 为 2,957.88 ms、GPU Hot 为 2,532.57 ms、EXP 为 107.05 ms。K3、K5 的 Decode 主要耗时是 GPU Hot。K1、K2 是单请求，缺少同批跨请求机会。请求的任务、文本和路由分布不同，不能把差异单独归因于请求数或输入长度。

![分阶段关键路径](figures/05.png)

[空闲分析](resource_idle_interval_analysis.csv)显示 B1 的 ATT 与 EXP 核心从未重叠。保持 Hot 优先与整批屏障时，GPU 在 PIM 服务期间空闲。[逐请求证据](distinct_request_witnesses.csv)在 817 个层与步的组合中找到不同请求的数学独立性。原任务图未发布可供同时发射的 ATT 与 EXP，实际同时就绪为零。仅 K6 Prefill 就有 1,220 个冷组包含多个请求，拆分将改变实际 GPU 形状、工作区和回收条件。同一 Token 必须依次满足 Attention、O、残差与归一化、Router、派发、专家、Scatter 和 Combine 的依赖。层间纯屏障代价无法用整批发布时刻独立识别。

[分析界](potential_overlap_upper_bound.csv)只对有不同请求见证的同层同步骤，取两类核心区间并集长度中的较小值，再跨层求和。固定 B1 服务需求，忽略拆分成本与额外冲突，Prefill 的 ATT 只含 KV 页。六批相位占比最高分别为 K5 Prefill 的 1.22% 和 K4 Decode 的 2.71%。K6 对应 642.92 ms 和 107.05 ms。它只约束这一类重叠，未覆盖跨层、跨步、GPU 或通信隐藏。当前没有实现任何流水线收益。

[忙闲时间线](figures/07.png) · [条件重叠窗口](figures/10.png) · [机会清单](pipeline_opportunity_inventory.csv) · [依赖约束](dependency_safe_overlap_analysis.json)

## 7　适用范围、回归和复现

Mode A 使用整算子计时，GPU 权重访问未进入逐 Bank 原生域。只可分析依赖和显式通信。链路与端点参数仍为敏感性假设。60 批清单中有 1,304 个缺测键、253,016 次调用，其中 1,259 个键是 ColdInputCast。其余六类为 DispatchIndices、KVToATT、QKVToATT、PositionEmbedding、RouterWeightCast、RouterWeightWiden。缺测会影响批次拆分成本、释放时刻和可隐藏窗口。K6 Decode 仅 DispatchIndices 中点就有 70.61 ms，与条件重叠界同量级。中点用时本身不等于误差。[逐类影响](gpu_gap_impact.csv)与[原补测包](../../../freezes/Hetero-PIM-Base-v1/run03/targeted_gpu_calibration_scripts/README.md)保留七个独立留出、GPU-only 稳态重复和真实数值样本计划。没有租用 GPU 或重新采集数据。

[回归](regression_results.json)与[独立账本](ledger_check.json)检查六批 96 个阶段步骤、4,608 次 Combine、711,123 个冷行及所有 GPU 调用和通信量。第二次运行核对 26 份确定性输出。原仓库 10,053 个文件和其余 15,146 项保护摘要前后一致，已有 5 个未跟踪目录保持原状。首次单层测试暴露了时钟重建断言，已修正为从零发出原屏障锚点并完整重跑，不重复计费。

在本目录运行 `bash reproduce.sh --verify` 核验本包、冻结归档和历史 run03。运行 `bash reproduce.sh` 使用原路径的本地依赖和归档脚本，在同级新目录执行完整诊断并比较确定性产物。不会重新冻结或写入历史。各批 waves.csv.gz 以 ps 记录逐任务 grant、核心、release、wave_end。相同 wave 的时间只按一次汇合计入总账。原生周期探针 mask 的低四位依次为 MAC、缺权重、输入等待和同步阻塞。

## 8　提交研究者决定

1. 建议仅接受固定汇合 B1 作为普通并行探索性对照，维持通用并发 NO_GO。优先复核 8 对实际倒序和 16 对并列拆分。
2. 建议暂缓机制设计。当前同层分析界较小，且跨请求可发射性尚未验证。若继续评估研究动机，应先取得独立就绪、工作区和同通道争用证据。详见[最低证据条件](pipeline_design_requirements.md)。
3. 建议保留现有补测包，待确认研究问题后再集中标定。其余缺口见[登记表](remaining_gaps.csv)。

本轮止于冻结、并发验证和诊断，等待审核。
