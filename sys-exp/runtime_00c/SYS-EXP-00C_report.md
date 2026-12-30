# SYS-EXP-00C｜六栈异构 HBM-PIM 端到端集成验收

2026 年 12 月 29 日 · Architecture B · Qwen3-30B-A3B · 研究者审核稿

## 1. 实验摘要

**六个代表批次完成严格阻塞的无时延功能回放。完整条件时序执行、功能冻结与论文性能准入均未通过。** 现有 EXP 端点无法容纳本轮同时预留的窗口，ATT 暂存区也缺少物理绑定。没有任何一个 Batch 获得完整原生时序。本轮未改变冻结标志，未启动 PIPE-EXP。

|验收项|结果|可核验边界|
|---|---|---|
|FULL_SYSTEM_FUNCTIONAL_EXECUTION|CONDITIONAL_GO|6 批执行图、信用、页和生命周期，端点存储仍为假设|
|FULL_SYSTEM_CONDITIONAL_TIMING_EXECUTION|NO_GO|253,016 次 GPU 调用未计时，缺逐批闭环|
|FUNCTIONAL_BASE_FREEZE|NO_GO|端点容量与实现仍须闭合|
|CONDITIONAL_TIMING_BASE_FREEZE|NO_GO|未得到可完整执行的时序配置|
|FORMAL_PERFORMANCE_READINESS|NO_GO|误差、基线、通信、工作区、数值和竞争证据不足|
|PIPE_EXP_IMPLEMENTATION_READINESS|NO_GO|基础执行与资源边界尚未冻结|

[实验矩阵](experiment_status.csv)覆盖 A–T，共 25 项 PASS、1 项 FAIL、8 项 BLOCKED、3 项 NOT_VALIDATED。[图件总览](figure_review.png)及 [机器可读配置](hetero_pim_base_v1.yaml)随报告交付。

## 2. 历史基础与输入审计

输入来自相邻的 moe-pim-research、sys-exp 和 sys-exp-gpu。已核对 00/A、B-0、B-1A、B-1B、B-2、B-3、GPU 和 B-FINAL 报告、工作负载适配器、硬件与容量表、真实导出包和内部清单。GPU 数据在原 FINAL 解压目录读取。模型版本为 ad44e777bcd18fa416d9da3bd8f70d33ebb85d39。沿用独立画像分类，逐层固定 96 热、32 冷，共 4,608 热专家与 1,536 冷专家。原部署和 E3 哈希见 [输入清单](integration_input_manifest.json)。本轮全部新增代码保存在独立目录。

## 3. 六栈联合模拟架构

六个 Stack 各含 4 Normal、2 ATT、2 EXP Die，总共 48 Die、384 Slice 和 6,144 Bank。每栈具有独立原生控制器、Bank、BG、Channel、PC、刷新和版本状态。AttAcc 改版 Ramulator2 库原来每个加载实例只有一个活动域，本轮用同一编译产物的六份独立加载实例隔离状态。单线程选择当前库，系统级时序只经原 SYS-EXP EventEngine 推进。每个独立诊断可新建域，同一诊断内保持状态。

[架构图](figures/01.pdf) · [资源表](multi_stack_resource_registry.json) · [联合子链](joint_fixture.json)

## 4. 全局时间推进

统一使用整数 ps，向原引擎提交精确有理数 ns。HBM、ATT、EXP 周期分别为 769、2,000、1,000 ps。消费者在不早于完成时刻的首个本域时钟沿唤醒，最多等待不足一拍。例中 8,210,000 ps 的到达在 8,210,613 ps 对齐 HBM。六域在诊断终点均为 16,269,733 ps。GPU 局部计时按整算子结果一次取整到 ps。见[时钟图](figures/02.pdf)和[验证记录](global_clock_validation.json)。

## 5. DRAM 资源与持续状态

首批六栈同时释放，写栈 0、2 返回 37.681 ns，其余读栈返回 31.529 ns。命中没有附加 ACT，地址冲突触发 PRE，刷新后版本保持。满控制器拒绝和重试、不同控制器同刻接受、重复 UID、二次交付均有测试。K6-00 第 6 步从层 0、12、20、24、35、43 各抽取一条冷路径，按层序调用原 EXP，逐次只允许目标栈的本地字节增加。该组输入已准备好，未计中间各层。

[六栈诊断时间线](figures/09.pdf) · [逐栈派发](native_six_stack_dispatch.json) · [刷新与队列](refresh_and_resource_tests.json)

## 6. GPU–PIM 通信端点

A 双向普通访存仅用于诊断。B 传 Prompt KV 或 Decode QKV，C 返回 FP32 Attention，D 传冷专家输入，E 返回 FP32 专家输出。F 禁用。单 Token 每层 Q/K/V 为 8192/1024/1024 B，ATT 返回 16384 B，单专家行输入和返回为 4096/8192 B。最大分片 16384 B，物理载荷 32 B 对齐。控制头另计。32,779 B 非对齐消息通过三片重组与字节比对，满通道和共享端口均触发拒绝并成功重试。

[协议与所有权](communication_protocol_spec.md) · [路径图](figures/03.pdf) · [测试](communication_runtime_tests.json)

## 7. 通信参数及证据

沿用 B-3 保守、参考、乐观场景 5.202、10.403、20.806 GB/s。三者均为 SENSITIVITY_ONLY。单 PC 占用 DQ/TSV，同 Channel 共用 CA 与控制器，跨栈共用假设的单 GPU 服务端口。全局服务上界取共享端口和目标通路约束中的较小值，不能把每栈标称 665.6 GB/s 配给每条消息。控制与同步进一步压低有效载荷速率。外部端点请求未逐命令参与原生刷新仲裁，未声称物理链路实测或精确 CA 竞争。

## 8. 数据精度与线格式

BF16 GPU 模型保持原 Router 决策和权重。冷权重约定离线部署转 FP16，QKV、冷输入在 GPU 端显式转换，KV 以 FP16 存储，原 PU 按 FP32 累加和返回。返回转 BF16 后按原位置 Scatter，权重及结果扩大到 FP32 做加权求和，最终转 BF16。合成测试覆盖最近偶数舍入、次正规值、溢出、NaN、Inf 和有符号零。非有限输入与转出非有限结果均拒绝。

BF16 容差 0.006，FP32 合成容差 1e-6。原 Prefill 与 Decode 权重最大和偏差为 0.0029296875、0.0025634765625，逐位核对派发，无二次归一化。协议与离线合成数值通过。没有真实激活、部署后权重及参考输出，REAL_MODEL_NUMERIC_VALIDATED 为 NOT_VALIDATED。[数值证据](numeric_validation_evidence_register.json)

## 9. ATT 多 Context

复用 ATT-EXP-06 Sharing-aware Reconfigurable PU、GQA 32/4、Layout D、Extended-M6、S0、原 VTB、BG Softmax 与 R0/SRNU。目录以 Batch、请求和层为逻辑键，KV 页按原 Head 和块奇偶映射。相同 Slice 只有一个活动块。追加后保存已排空状态，计算前恢复。末步采样后释放，最终 KV 长度是 527 或 2,063。

K3-00 同一 Slice 上 R0、R2 按 0、2、0、2 交替，长度各从 512 变为 513、514。原生诊断分别覆盖直接 VTB bypass 和先排空再恢复两条路径，后者四次各核验 544 个物理写后读地址。K1、K2 另测 513 与 2,049。六组完整功能目录最多 384 个逻辑 Context，单 Slice 描述符峰值 18,272 B，限额 131,072 B。未逐 Context 运行全模型原生 PU。

[生命周期图](figures/04.pdf) · [物理可见性](native_append_barrier.json) · [原生局部时序](att_multicontext_timing_results.csv)

## 10. EXP Prefill 多 Token 执行

保留 Balanced G4、Layout B、L32、E3、Gate/Up/Down 与 ECG 独占。P2 路径按真实行序发送和归还。K1-00 第 0 层专家 35 共 46 行，分 16、16、14 行执行。第 6 层另有 27 行 Prefill 和 1 行 Decode，共 74 行派发、执行和归还。原 Task.complete 逐行检查 4,718,592 有效 MAC。后端记录 21,823,488 次返回和 698,351,616 B 本地权重读取，FIFO 峰值 256 B。没有从总行数推断完整模型的实测权重访问。独立六栈抽样与联合夹具不计入该 74 行。

[分段结果](exp_large_dispatch_results.csv) · [原生组记录](exp_prefill_execution_tests.json)

## 11. 有限队列及回压

GPU 待发视图、在途、端点、ECG 等待、运行、待返回、确认归还逐级检查。窗口满时保留待发位置，归还后重试。原 deque 前的 16 行上限来自外部夹具，硬件深度未知。六批共出现 41,561 次窗口满后重试。深度 1、4、16 的协议测试覆盖重复、跳转、提前释放和重复完成。图中信用占用以行计，不能折算成等待时长。

[信用状态图](figures/05.pdf) · [负例](exp_backpressure_tests.json)

## 12. GPU 性能模型闭合

重新审查 A100 原始事件、实现和形状。00C-v2 只把同实现、同阶段、同连续布局和行数的 CrossHalfCast 用于 14,209 次 ColdInputCast。另有 88,631 次 HotExpert 和 4,473 次 ExpertReturnCast 使用此前留出的同键实测。其余插值保持原训练集的同签名相邻点。原 Model B 的 224 点 MAPE 6.8154%、P95 26.579%、最大 93.199% 只描述旧版本，v2 没有新的独立误差。完整 SwiGLU、SDPA、旋转与加权求和只在原测量范围内计入，HF 实现等价性仍受限。

|调用分类|00B-FINAL|00C-v2|
|---|---:|---:|
|准确键查表|1,702,365|1,809,678|
|区间插值|407,975|314,871|
|不支持|139,200|139,200|
|阻塞|128,025|113,816|

缺失 1,304 个形状键。PositionEmbedding 960 次，DispatchIndices、RouterWeightCast、RouterWeightWiden 各 46,080 次，ColdInputCast 67,736 次，KVToATT 2,880 次，QKVToATT 43,200 次。缺口表逐项保留形状、字节口径、依赖和原因。没有用 2048 列转换代替 8 列转换，也未给布局打包赋零时延。

[覆盖图](figures/08.pdf) · [参数表](gpu_latency_parameter_register.csv) · [补测清单](future_gpu_measurement_requirements.csv)

## 13. 严格阻塞基础执行路径

原 Workload Adapter 确立顺序。Embedding 和位置处理后，每层依次为归一化、QKV、Q/K Norm、RoPE。Prefill 在 GPU 执行 SDPA 并写 KV，Decode 追加并执行 ATT。O、残差与归一化完成后才允许 Router，再按冷热分区保持原相对顺序。所有 Top-8 行归位才进入加权合并和残差。48 层后 Final Norm、LM Head、Sampling 产生下一条记录。功能路径只沿既有边检查完成，不另建调度引擎。未知时长不提交到 EventEngine。

[Prefill](figures/06.pdf) · [Decode](figures/07.pdf) · [运行时接口](source/system_runtime.py)

## 14. 单层完整执行

K1-00 第 6 层按零起始编号。Prefill 的 141 个节点包含 4,069 热行和 27 冷行，首步 Decode 的 38 个节点包含 7 热行和 1 冷行。两次均在所有行返回后完成 Combine。独立 L1 联合诊断在同一个 EventEngine 内执行 B、原 ATT、C、返回转换、O，以及预备好输入的 D、原 EXP、E、返回转换。中间 Router 和热专家没有进入该诊断，不能用其终点作为整层延迟。[单层顺序图](figures/10.pdf)按序号展示，完整时间线仍为 BLOCKED。

## 15. 单请求 48 层执行

K1-00 读取 512 个输入 Token，按原 Trace 处理 Prefill 首个输出和 15 个 Decode 输出，完成 768 个层实例、33,698 个逻辑节点。202,368 行中热 197,088、冷 5,280。48 个 Context 各追加 15 次后释放。输出 ID 来自原评估记录，只验证生成步衔接。

## 16. 多请求 48 层执行

按 K3、K5、K2、K4、K6 递进。K2 是长上下文单请求对照。下表所有组都走完 16 个生成阶段。峰值列给出每 Slice 描述符占用。

|批次|B × L|节点|冷行|最大冷组|Context 数|峰值 B|
|---|---:|---:|---:|---:|---:|---:|
@BATCHES@

详见 [功能记录](functional_batches.csv)、[KV 生命周期](kv_lifecycle_validation.json)和[生成步节点图](figures/11.pdf)。检查点按步原子更新，保存已完成结果。中断后从独立 Batch 入口重建暂态，未实现原生库的任意时刻快照恢复。

## 17. 真实负载执行范围

|级别|已执行|限制|
|---|---|---|
|L0|历史两轮回归和各阶段确定性重建|历史证据按原范围解释|
|L1|单 GPU、ATT、EXP、双向链路和联合子链|独立已准备输入|
|L2|K1 第 6 层 Prefill 与首步 Decode|功能全层，原生局部|
|L3|K1-00 全路径|无时延|
|L4|另五组各首批全路径|无时延|
|L5|60 批图和任务守恒|其余 54 批未做逐节点功能执行，60 批均无完整时序|

全部 260 请求共 960 张任务图、46,080 个层实例、2,801,960 个节点。Prefill 路由 15,974,400 行，Decode 路由 187,200 行。热专家输入 123,206,017 行，冷专家输入 6,086,783 行。按原逐行回调粒度估计，仅冷权重返回就约需 1,795,065,348,096 次事件。该数字仅用于成本评估。没有用固定延迟或未经验证的压缩替代详细后端。逐批边界见 [batch_execution_scope.csv](batch_execution_scope.csv)。

## 18. 任务及消息守恒

六批共 26 个请求、33,280 个输入和 416 个输出记录，完成 276,213 个节点。12,218,157 行热任务和 711,123 行冷任务合计 12,929,280 行。按 token、slot、expert 与原始权重逐位检查，归位后才通过 Top-8 屏障。不含 Terminal Probe。所有 Context 释放，末尾没有待回收信用。

1,460,934 条功能消息收到等量完成确认。1,659,366 个物理片段包含 12,508,237,824 B 载荷及 53,099,712 B 头部，共 12,561,337,536 B。功能消息按 Slice 和行维护有界状态与计数。原生局部消息保留逐片时刻。死锁结论只覆盖实际执行集合。地址审计涵盖部署区间与回放页边界，未逐访问生成全批 DRAM 流。

[守恒记录](task_conservation_report.json) · [消息](message_conservation_report.json) · [负例](negative_runtime_tests.json) · [检查范围](full_system_execution_validation.json)

## 19. 时间归属

GPU 整算子时长包含其内部 HBM 访问，普通访存诊断独立。ATT、EXP 已含局部供数与等待，不追加 Ramulator 时长。链路服务含建立、载荷、通知与同步，竞争排队另由可用时刻决定。以事件唯一性、时段连续性、服务分项、外部流量为零等断言复核。没有实现 Mode B。GPU 权重流量与 PIM 的 Bank、控制器级竞争仍不可推断。

[时间矩阵](latency_ownership_matrix_final.csv) · [访存矩阵](memory_accounting_matrix_final.csv) · [边界](mode_a_limitations.md)

## 20. 运行容量

三种容量场景、12 种阶段规模、6,144 Bank 共 221,184 次 DRAM 校验通过。继承 FINAL 工作区、生存区间和权重映射，另按 16 KiB 页保守保留整组 FP16 发送张量、BF16 Router 权重、索引代理、信用描述符与必要的 FP32 返回区。保留原发送、接收和 Combine 空间。K6 Prefill 新增 179,945,472 B，从 Normal 各 Bank 空闲区实际分配，元数据独立计入尾部。参考余量从 1,910,046,720 B 变为 **1,730,101,248 B**。再施加 1,168,588,800 B 压力，聚合余量 561,512,448 B。额外压力可能与已申报区间重合，库内部峰值仍未知。

**端点失败项**。本轮按窗口并存预留，每行输入 4096 B、待返结果 8192 B、描述符假设 64 B。16 行合计 197,632 B。1B 的 EXP 端点每 Slice 只有 8,448 B，即使全部用作该窗口，仍缺 189,184 B。该差额是当前协议预留与已列存储的差，不是芯片最小新增 SRAM 的证明。ATT 每 Slice 16,384 B 流式暂存也未证明可绑定已有空间。不能从其他 Die 借用余量，不能默认未列出的基底 SRAM 存在。

[Bank](runtime_bank_watermarks.csv) · [Slice 与 Die](runtime_buffer_high_watermark.csv) · [新增地址](runtime_extra_segments.csv) · [缓冲清单](runtime_buffer_inventory.csv) · [容量图](figures/13.pdf)

## 21. 基础系统时序

采用 PARTIAL_KNOWN_TIMING 与 SYMBOLIC_TIMING。全 60 批已知 GPU 工作量求和约 176.168 s。六个代表批次已知 GPU 工作量求和约 17.464 s，另外还有 24,892 次未计时 GPU 调用。以上均为整算子模型的已知部分，无法据此得到一批的实际完成时刻。局部忙碌、未分配时段、刷新、本地字节、队列峰值及逐栈流量分别提供。各端口累计忙时可能交叠，不等于设备墙钟。完整模型空闲时间未知。

[已知 GPU 分解](figures/12.pdf) · [按步记录](baseline_timing_results.csv) · [原生资源](baseline_resource_statistics.csv) · [栈流量](stack_traffic.csv)

## 22. 条件性能结果

每步保留表达式 G_known + Σ nᵢtᵢ + 打包与控制 + ATT(前态) + EXP(前态) + 传输服务 + 未包含的等待。未知 GPU 项逐步展开见 [symbolic_terms.csv](symbolic_terms.csv)。只有硬件前态和时钟一起推进后才能对后几项求值。未给出完整 CONDITIONAL_MODEL_RESULT。TTFT、TPOT、逐步 Decode 总时延、端到端时延和吞吐量均 BLOCKED。GPU-only 每组仅一批，K1 是未预热首轮，只保留 REFERENCE_ONLY，未计算加速比。

## 23. 参数敏感性

使用预登记的假设。32 B 头部下 K6-00 的 B–E 串行服务量在保守、参考和乐观场景分别约 1196.23、598.11、299.06 ms，仅含链路服务。16 B 和 32 B 控制头均占一次 burst。64 B 只作双 burst 解析扫描。六批深度 1、4、16 的满窗口重试计数分别为 703,524、173,683、41,561，前两者按组长投影。GPU 插值误差采用原 MAPE、P95 和最大误差对已插值工作量作扰动，不能作置信区间。缺失算子只给出单位扰动系数，不设时长范围。容量对三场景和 K6 工作区压力单列。

[敏感性图](figures/14.pdf) · [参数证据](parameter_evidence_register.csv) · [扫描结果](baseline_parameter_sensitivity.csv) · [服务场景](conditional_performance_scenarios.csv)

## 24. 历史回归

历史初轮与终轮各 15 + 203 + 12 = 230 项通过。B-0、1A、1B、2、3 的确定性子集分别复核 18、33、27、66、7 项。FINAL 重建匹配 135 份。本阶段在独立输出目录和进程再次运行，@MATCHES@ 份结果 SHA-256 一致。复跑共用已重建的原生库和经检验的输入，复制配置不计为独立匹配。原仓库 10,053 个文件和 SYS-EXP 历史及 GPU 导出 16,573 个文件的清单一致，HEAD、五个既有未跟踪目录和跟踪文件差异均未改变。

保留首轮诊断记录。历史汇总路径少写 history 已修正并重新汇总。无冷任务的步缺峰值字段已按空队列处理。多请求同 Slice 未及时排空的问题改为追加后保存再恢复，增加原生 RAW 和冲突拒绝测试。K1 首步未覆盖六栈，额外的逐栈诊断改用原 Trace 中有六栈单行调用的 K6 第 6 步。初次提示词聚合发送的诊断改为逐页交付并消费后重跑。未改历史预期。

[历史回归](regression_results.json) · [独立复跑](deterministic_reproduction.json) · [保护快照](source_protection_final.json) · [日志](logs/)

## 25. 剩余缺口

离线可复核端点所有权、地址、控制描述符、严格阻塞协议和回归。需要 GPU 的项目包括剩余转换与索引、页打包、库峰值、独立验证和真实数值。需要硬件依据的项目包括物理端点、共享链路、刷新与命令竞争。公平 GPU-only 稳态参考单独阻塞论文对比。完整缺口、责任范围与建议见 [remaining_gaps_final.csv](remaining_gaps_final.csv)。

## 26. 功能冻结准入

**NO_GO。** 六批 Trace 驱动执行可用于软件检查。EXP 端点同时预留校验失败，ATT 暂存没有绑定。当前软件执行依赖显式的有限抽象缓存，尚不能证实这些数据都可在固定资源内驻留。真实模型数值不是本级判定失败的原因。[F 级记录](functional_freeze_readiness.json)

## 27. 条件时序冻结准入

**NO_GO。** 已有原生闭环和参数化链路，但尚无连续的完整计时 Batch。缺失 GPU 时间和设备状态相互影响，不能跳过未测段。即便同意链接场景，也仍需完整执行证据。[T 级记录](timing_freeze_readiness.json)

## 28. 正式论文性能准入

**NO_GO。** 需额外验证 v2 误差、真实模型输出、工作负载覆盖、稳态基线、库空间与必要的竞争模型。物理通路证据不足，不能将条件结果升级为论文结论。[P 级记录](formal_performance_readiness.json) · [六项准入图](figures/15.pdf)

## 29. 后续 PIPE-EXP 前置条件

保持现有 4:2:2、96/32、原 PU、E3 和阻塞顺序。首先证明队列和端点可落地，复验功能与容量，再补足时序输入并取得完整基线执行。研究者确认范围和验收后才能另行决定后续阶段。本轮在审核点停止。

## 30. 复现及交付说明

在本机运行 ./reproduce.sh --verify 检查交付包。运行 ./reproduce.sh 将在 SYS-EXP-00C 下创建新的 replay 目录与独立工作目录，重建回归、复跑本阶段、生成图表并与本次确定性清单比较。需要保留原工程、虚拟环境、FINAL 解压输入和本地工具链。该脚本不访问远端 GPU。程序入口及依赖在 [source](source/)，图件按 01–15 编号保存 PDF、SVG、PNG。10 和 11 只展示顺序与节点数。原始失败日志留在首轮目录，干净复现不制造历史失败。

### 待研究者集中确认

1. **端点存储归属。** 建议优先核查既有端点及基底控制存储的可用区间和互斥证据。若无法覆盖当前窗口，应重新审定协议的驻留规则及面积账本。现有证据不足以接受 16 行硬件深度。
2. **GPU 测量范围。** 建议保留 v2 同形状查表，先审核 1,304 个未覆盖键及布局打包的真实实现，再决定是否单独授权测量。还需新的独立留出集。
3. **通信适用范围。** 建议保留 B-3 三档作为敏感性，并要求说明控制总线和刷新仲裁后再评估物理可信度。不要把单端口场景设为已测硬件。
4. **验收边界。** 建议接受六批无时间功能回放与局部闭环作为本阶段证据，暂缓 F、T、P 和 PIPE。没有启动新的优化、采集或论文性能比较。
