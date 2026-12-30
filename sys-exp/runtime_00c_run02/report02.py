from common02 import *
def md(name,s):(Q/name).write_text(s.replace('§',chr(96)).strip()+'\n')
def run():
 test=j('detailed_fast_equivalence_tests');rep=j('deterministic_reproduction');long=j('long_group_diagnostic')
 v=data('simulator_wallclock_speedup');repv=rows(Q/'repeat_host/simulator_wallclock_speedup.csv')
 label=['K1-00 第 0 层专家 35，46 行','K6-00 第 31 层专家 26，前两行','K3-00 同片双 Context，四次 GQA','六栈混合访问，2,304 条请求']
 speed='\n'.join(f"| {name} | {float(r['detailed_s']):.4f} | {float(r['fast_s']):.4f} | {float(r['host_speedup']):.2f}× | {float(t['host_speedup']):.2f}× |" for name,r,t in zip(label,v,repv,strict=True))
 perf='''| 测试范围 | 详细模式墙钟 s | 快速模式墙钟 s | 本次 | 复跑 |
|---|---:|---:|---:|---:|
'''+speed
 md('simulation_mode_spec.md',"""# 模拟执行模式

## DETAILED_MODE

默认使用 run01 重建的 1B 控制器、原生 IDRAM、原 ATT 与 EXP 计算和六个独立动态库实例。EventEngine 按严格依赖串行分配系统区间，整数 ps 描述硬件时间。每个域按原 769 ps 时钟推进。ATT 和 EXP 周期分别为 2,000 ps 和 1,000 ps。共同使用的性能口径关闭逐权重文件，保留每条原生访问、原 UID、完成记录和统计断言。另做单行开启日志的对照。

## EXACT_FAST

§fast_mode_backend/build.sh§ 从已校验的 1B 临时重建产物复制 binding 和原 FIFO，运行 §build.py§ 生成独立控制器，再以相同编译参数链接原 Ramulator。保持原 Stream、PU、IDRAM 库及其配置。源码替换的每个锚点必须唯一。启用时显式选择本轮临时库，六栈使用独立文件和状态。

1. 每条成功入队操作唤醒对应通道。每拍保留 IDRAM tick、到期完成、版本与 RAW 更新、刷新触发。刷新拍全唤醒，相位错开配置退回逐通道检查。忙通道按原编号顺序处理。
2. 仅当队列为空、刷新状态为空且恢复时限已到时才清除位。原分支在此期间不调用 run 或 maintenance。未完成的列传输由全局 completion heap 继续处理，不能据此跳拍。
3. §batch.inc§ 将原 Python 的提交、深度拒绝重试、逐拍推进和按原 UID 顺序首次成功轮询放入 C++。拒绝时保持游标。返回的 16 列含原 15 字段和实际 poll 时刻，校验重复领取及序关系。未合并访问、未跳过 S0 或 L32。EXP 仍由原 heap 与 stream_advance 驱动。
4. 适用域为测试覆盖的合法整型输入、同步单线程、原 reference 参数和本地探针。§adapter.py§ 是批处理入口。EXP 仅使用控制器优化。不得据此替换未核对的后端、将消息注入未定义端口或切到异步执行。

## 诊断与准入

§meter.py§ 只给详细控制器副本加计时器，§bench02.py§ 单独测 Python/C++ 热调用。计时副本不能作为速度依据。未实现或使用近似聚合、固定专家延迟或按行预存结果。验收标准为观测量逐项相等，任何不一致都应保留详细模式。两次新进程的耗时允许波动。""")
 md('fast_mode_error_report.md',f"""# 局部等价性与墙钟

{perf}

[逐项完成记录](fast_mode_validation.csv) 共 {test['units']} 项，覆盖 48 个 EXP 行、4 次 ATT、18 组访存。完成时刻的平均、P95、最大绝对误差均为 0 ps，平均、P95、最大相对误差均为 0%。每组结束时的公开资源计数一致，含 local_busy_ps、command_busy_ps、refresh、队列等待与冲突。逐请求时间、开行摘要、MAC、FIFO 峰值、令牌顺序、原生读写版本、六栈时钟和完成 UID 由 [详细与快速模式对照](detailed_fast_equivalence_tests.json) 关联到原始文件。两组运行分别重建库并重复比较。

墙钟来自各次运行的 perf_counter_ns，包含该探针的主机处理。K3 包含独立一页写入与回读和 Context 驱动，混合访存包含多次队列饱和。主机同时可能有独立诊断，未做固定频率或置信区间实验。禁止把这些倍数用于论文硬件对比或推至六栈完整负载。

K6 的 2,226 行在局部对照后追加执行一次，使用相同的原生快速路径和原 run01 链路刺激。没有 2,226 行的逐项详细模式对照。对比中的 K6 前两行接在 K1 之后，长组单独初始化，初始刷新相位不同。两组绝对时间不可直接拼接。没有独立校准、训练或近似降阶。未观察的内部字段不作等价保证。""")
 cb=j('callback_overhead_profile');nat=cb['native_meter']['inclusive'][0]
 plain=data('plain_profile')[0];cost=data('full_workload_event_cost_estimate')
 reasons=['BG0 复用、I0 分片接收和确认端口未证实','跨 Context 暂存和输出保持缺失','协议回放通过，物理数据驻留未闭合','本轮局部用例逐项相等','无完整计时批次','端点容量是硬门槛','缺完整系统执行','链路、GPU 独立验证和端到端数据不足','基础系统未冻结，本轮停止']
 grades='\n'.join(f"| {key} | **{x['decision']}** | {reason} |" for (key,x),reason in zip(j('acceptance_v2').items(),reasons,strict=True))
 batch='\n'.join(f"| {r['batch']} | {int(r['nodes']):,} | {int(r['cold']):,} | {int(r['max_group']):,} | {int(r['missing_gpu_calls']):,} |" for r in data('functional_batches_v2'))
 gtable='\n'.join(f"| {r['operator']} | {int(r['keys']):,} | {int(r['calls']):,} | {r['status']} |" for r in data('gpu_missing_operator_audit'))
 doc=f"""# SYS-EXP-00C run02 端点存储、模拟加速与系统时序验收

2026 年 12 月 29 日 · 研究者审核稿 · 以独立 run02 目录保存

**功能级冻结、条件时序冻结、正式性能评估均为 NO_GO。** 六批真实任务的无时延回放通过。原端点没有足够的物理接口证据保证分片在消费者确认前始终有合法存放位置，GPU 仍有 253,016 次调用缺时延。完整计时批次为 0，未报告 TTFT、TPOT、吞吐或利用率。可采用的新增能力限于有实测对照的局部模拟加速。

## 1　分级准入

| 项目 | 结论 | 直接依据 |
|---|---|---|
{grades}

实验保持 Architecture B、原 EventEngine、六栈各 4 Normal / 2 ATT / 2 EXP、Qwen3-30B-A3B、A100-SXM4-80GB 参考、每层 96 Hot 与 32 Cold、严格阻塞和 Mode A。沿用 ATT-EXP-06、Layout D、Extended-M6 与 EXP Balanced G4、Layout B、L32、E3 原放置和 Gate/Up/Down。未改核心、增加 SRAM、改分类、引入流水或启动 GPU 采集。[run01 输入核验](input_audit.json) · [本轮假设](assumptions.yaml) · [九项状态](acceptance_v2.json) · [阻塞清单](remaining_gaps_v2.csv)

## 2　EXP 的物理边界

原仓库 §experiments/run_ecg.py§ 第 97–103 行和 §docs/expert_ecg_granularity.md§ 给出每 BG 四个独立 512 B 分区与专用 64 B Gather。四个 BG 共 8,448 B，每 Die 八个 Slice 的账面总量为 67,584 B。§expert_sim/computing_group.py§ 中 BG0 为归集根，BG 半双工和跨 BG 通路各按 16 B/周期计。未找到允许将分区串联寻址、复用为外部 DMA 缓冲或改写原端口仲裁的依据。Python 队列、UID 集合、轨迹与仿真对象只在主机核查时使用。

| 方案 | 需求 | 结果 |
|---|---|---|
| run01 同时预留 16 行 | 197,632 B | 对 8,448 B 总量的原缺口 189,184 B 仍保留 |
| E1 单行复用 | 8,192 + 64 + 32 = 8,288 B | 保留 Gather 后即使合并所有数据槽仍差 96 B，实际分区不可默认合并 |
| E2 单信用分片 | 输入 512 B、返回 256 B，每次另持有 96 B | 在 BG0 假设分配两槽，预留 1,024 B，峰值 608 B，返回峰值 352 B。只有几何容纳和协议验证 |
| E3 复用其他原有空间 | 不新分配 | I0、Z、激活暂存及两个输出槽均有满占用证据，缺少其他合法访问路径。此处 E3 指复用提案，不改变原专家放置 |

K1-00 第 0 层专家 35 首行的四个 Bank 均在第 0 周期预留 4,096 B，完整广播至 538 周期后提交。每个 Bank 的最后一次 Gate/Up 读取均未超过 input_done，最晚释放在 258,716 周期。Down 的 Z 存储为每 Bank 1,536 B，激活暂存 8 B，双输出槽各 64 B，权重 FIFO 限 256 B。32 次归集各 256 B，合计 8,192 B。原接口未证明八片可独立写入 I0，也没有保证本地归集后等待外部消费者。把输入提前释放、借用 Gather 或把计算期间的私有数据覆盖均不能作为修复。

若坚持 BG0 原子输入，在假设四槽均可用时，含 96 B 控制最少再需 2,144 B。若必须整行保留输出，最少再需 6,240 B，按 512 B 槽扩展需 6,656 B。按 1B 参考场景，三者每 Die 的 SRAM 单元面积增量约为 {100*area(2144)['reference']:.5f}%、{100*area(6240)['reference']:.5f}%、{100*area(6656)['reference']:.5f}%。计算为每 Slice 增量乘 8、再乘 SRAM 单元比例并除以占用率和面积密度。没有端口、布线和绝对面积标定。若能证明现有直达通路，容量下界可为 0，现有证据不能给出唯一硬件增量。未增加任何物理资源。

[绑定清单](exp_endpoint_storage_binding.csv) · [原生 I0](native_I0.csv) · [MAC 生命周期](native_mac_lifetime.csv) · [原生归集](native_gather.csv) · [三场景面积](exp_endpoint_capacity_validation.json)

![EXP 容量](figures/01.png)

![原生生命周期](figures/02.png)

## 3　信用、长组与归位

一个候选信用覆盖同片全部 ECG，未批准物理窗口深度。待发行按已有排列索引留在 Normal DRAM，完整输入保留在 cold FP16 contiguous，输出写回 expert_result_FP32_envelope 并按原 Token 和 Top-K 槽归位。GPU 使用一个活动描述符及一个重试描述符，合计 128 B，位于原 16 KiB 页。端点仅持有活动条目。64 B 描述符按 16 个小端 uint32 实际编解码，含组内行号、批、步、层、专家、位置、请求、Token、槽、张量偏移及组身份。权重留在 GPU。32 B 头使用独立对齐单元，D 前四片各携带 16 B 描述符内容。控制字段属于待核实的协议提案。

授权后按 8 × 512 B 接收，全部消费后才允许计算，按 32 × 256 B 返回，最后一个消费确认才归还信用。对重复任务、重复 ACK、错误偏移、超长、未收齐即计算、覆盖、过早完成和跨 ECG 抢占执行负例。单行峰值为批准 1、在途 1、执行 1、ECG 等待 0，均在不同时刻统计。46 行与 2,226 行分别回压重试 45 和 2,225 次，确认 1,840 和 89,040 个片段，归位哈希一致，结尾无信用占用。

**补充范围核验。** 2,226 行对应六个代表批中的 K6-00 第 31 层专家 26。扫描全 60 批的实际最大冷组为 K6-02 第 10 层专家 50，共 2,903 行。对其另做两次协议边界回放，核对源路由、索引、缓冲范围与 2,902 次重试。未将该组计为额外完整批次。另按这三个真实组的索引产生 CPU 测试字节，在两块 512 B 软件测试区内检验 207,000 个分片的偏移、头部和逐字节回读。输入与输出分别校验摘要，不推定 PU 运算值或 I0 写入端口。[标记字节复验](tagged_fragment_roundtrip.csv)

在局部等价验证后，K6-00 的 2,226 行还完成了一次独立快速原生压力测试。原生 EXP 共执行 {long['totals']['MACs']:,} 次 MAC、{long['totals']['returns']:,} 次权重返回，{long['engine_events']:,} 个系统事件，主机耗时 {long['wall_s']:.2f} s。整组保持原有内存状态并逐行检查 E3 地址和完成序，使用 run01 链路刺激与单信用。该数据只能检验局部执行，不能充作 E2 传输时延或整层性能。

[协议定义](exp_credit_protocol_v2.json) · [状态转移](exp_buffer_lifetime.csv) · [负例](exp_buffer_reuse_tests.json) · [最大组](maximum_protocol_test.json) · [长组逐行结果](long_local_exp.csv)

![高水位](figures/04.png)

## 4　ATT 端点和屏障

**A1。** 取 FINAL 的 K1.R0.L0 首个 16 KiB 页，按 S0 每拍 16 B 的原通路提交 512 个 32 B 写请求。逐行核验提交后仍不可见，原生写完成后版本变为 1，再逐行回读。部分页发布被拒绝 512 次。另做链路片段到本地写入的顺序握手，始终等写入可见才发送下一片。没有证明外部接口能直写该 S0 或提供控制头存储。

**A2。** Decode 拆为四组 2,048 B Q 及 K、V 各 32 个 32 B 片段。K3 同片两个 Context 各切换两次，四次均读到 544 条已可见写入。Query 本地每组复制到两 Bank，逻辑 8,192 B 对应 16,384 B 内部流量。每 Bank 的 RF 与 VTB 各 4,096 B，VTB 负责 V 尾块。切换先排空，不挪用 BG Softmax、R0/SRNU、合并请求、描述符或迁移暂存。

**A3。** 原输出为两槽共 1,024 B，每头 512 B。四次原生 GQA 共 128 次 output.0 完成，当拍释放槽位。若 GPU 返回必须等到图中的 ATT_to_GPU 节点，单个 Context 需保留 16,384 B，仅用输出槽还差 15,360 B。480 个层与活跃 Slice 的组合都不支持完整驻留。K5、K6 每片四个 Context 若提前保留全部复制 Q，每个活跃 Bank 需要 8,192 B，192 个组合超限。此结论限定于所列驻留策略，不排除日后证明其他原有握手可用。

[本地存储与端口](att_endpoint_storage_binding.csv) · [原生页写入](att_page_writes.csv) · [原始信用](att_credits.csv) · [逐片屏障检查](att_barrier_capacity.csv) · [存储准入](att_endpoint_capacity_validation.json)

![ATT 存储](figures/03.png)
"""
 doc+=f"""
## 5　完整无时延回放与容量

六个代表批均执行 48 层 Prefill 和 15 次 48 层 Decode，顺序执行依赖、原始 Top-8 派发、逐位路由权重、上下文选择、KV 追加、排空与释放、结果归位和 Sampling 记录校验。总计 276,213 个节点、12,929,280 行专家任务，冷行 711,123。逻辑消息与最终确认各 1,460,934，分片 132,553,080。没有未归还信用、重复或丢失的完成项。B/C 按等长片段整除核算，D/E 逐行逐片执行协议。模型中待消费集合属于软件记账，不能替代物理存储。回放未建立硬件时钟，不把缺失项计作零。

| 代表批 | 节点 | 冷行 | 最大冷组 | 无计时 GPU 调用 |
|---|---:|---:|---:|---:|
{batch}

三种容量场景各 12 个负载阶段，共重核 221,184 条 Bank 记录。逐级汇总 13,824 条 Slice、13,824 条 ECG、1,728 条 Die 及 648 条按类型分列的 Stack 记录。ECG 检查四个工作 Bank、槽位限制及常驻权重。Normal 额外分配逐段与 FINAL 的占用、元数据尾和可用边界核对。通信、临时张量与独立新增区的 8,364 个映射段都在既有预留内，发送和接收的 147,456 B 页区足以覆盖协议候选的 2,080 B 和 544 B 峰值。GPU 的连续冷输入、归位、描述符与 BF16 权重均在原预留中，新增 DRAM、SRAM 均为 0 B。

K6 Prefill 在参考场景剩余 Normal 1,730,101,248 B。额外施加 1,168,588,800 B 的聚合压力后剩余 561,512,448 B。库内部峰值未测，独立端点门槛仍受阻。功能级冻结不要求证明全模型 BF16 和 FP16 的混合数值等价，但必须证明实际存储与执行正确。

[真实回放](functional_execution_validation_v2.json) · [守恒](endpoint_resource_conservation.json) · [逐步证据](functional_steps_v2.json) · [逐级水位](runtime_buffer_high_watermark_v2.csv) · [Normal 实际地址](normal_tensor_address_bindings.csv) · [边界负例](resource_boundary_tests.json)

![DRAM 容量](figures/09.png)

## 6　模拟开销与加速

原生探针的硬件模拟时长使用 ps。独立单行 PU 为 {int(plain['simulated_PU_ps']):,} ps，主机实际运行 {float(plain['wall_s']):.4f} s，约 {float(plain['returns_per_wall_s']):,.0f} 次权重返回/墙钟秒和 {float(plain['PU_cycles_per_wall_s']):,.0f} 个 PU 周期/墙钟秒，进程峰值 {int(plain['peak_RSS_KiB']):,} KiB。每行 294,912 个内部权重返回。选定热路径实际观测 {cb['ffi_calls']:,} 次 Python 对 C++ 调用，其中 stream_advance {cb['counts']['ffi.stream_advance']:,} 次。EventEngine.issue 只有三次，分别对应旧链路输入、局部执行和旧链路输出。

计时副本中活跃栈 advance 共 {nat['advance']['ns']/1e6:.2f} ms，含控制器执行 {nat['run_controller']['ns']/1e6:.2f} ms。UID 查询含未命中共 {nat['take_UID']['calls']:,} 次，计时 {nat['take_UID']['ns']/1e6:.2f} ms。原生插桩引入额外时钟读取，嵌套耗时不可相加。启用逐权重日志单行生成 {cb['io']['trace_B']:,} B，本次相对关闭日志的墙钟差为 {cb['trace_wall_delta_s']:.3f} s。缓存扫描与复制刷盘另测，见 [开销计数](callback_overhead_profile.json)。

以 48 个原生冷行的详细模式实测成本线性外推，仅 EXP 局部诊断的主机耗时约为 K1-00 {float(cost[0]['detailed_host_hours']):.2f} 小时、K6-00 {float(cost[1]['detailed_host_hours']):.2f} 小时、全 60 批 {float(cost[4]['detailed_host_hours']):,.1f} 小时。全量 6,086,783 行对应 1,795,065,348,096 次权重返回。该估计不含其他算子、E2 链路或全系统调度。

{perf}

精确快速路径保留每拍 tick、刷新与到期回调，仅过滤确定无动作的控制器轮询，并将原批量提交和首次成功轮询移入 C++。保留原存储时序约束，未采用近似模型。两次进程的 70 个对照单元完成时刻误差均为 0 ps，所验公开状态一致。范围外仍使用 DETAILED_MODE。

[模式规范](simulation_mode_spec.md) · [对照与限制](fast_mode_error_report.md) · [成本估算](full_workload_event_cost_estimate.csv) · [独立复跑墙钟](repeat_host/simulator_wallclock_speedup.csv)

![完成时刻差](figures/05.png)

![主机墙钟](figures/06.png)

## 7　GPU 与链路

复核 A100 原始数据和两个 benchmark 脚本，重新生成 00C-v2，结果与 run01 的逐键映射一致。全 60 批的 2,377,565 次调用中，精确查表 1,809,678 次，原模型插值 314,871 次，合计覆盖 89.36% 的调用。未支持 139,200 次，受阻 113,816 次。没有将原留出点扩入精确表后的结果视为新独立误差。

| 操作 | 缺失键 | 调用次数 | 状态 |
|---|---:|---:|---|
{gtable}

RoPE 消费预生成表，Gather 和 Scatter 消费索引，TopK 输出 FP32，WeightedCombine 接受 FP32 权重。上述计时没有包含缺失的生成和权重转换。KVExport 仅复制 BF16，不能覆盖 Layout D 排列和 FP16 转换。CrossHalfCast 只匹配同一阶段、形状、方向及连续布局。缺失键均无可信区间。§gpu_timing_parameter_spec.yaml§ 保留空值，§source/gpu02.py§ 可在复现环境接收完整的正有限 ns 映射，仅返回缺失部分的未标定扫描值。缺键、零或 NaN 均拒绝。

[逐类等价审计](gpu_missing_operator_audit.csv) · [待测的全部形状及方法](future_targeted_gpu_measurements.csv) · [GPU 准入](gpu_timing_closure_readiness.json)

![GPU 覆盖](figures/07.png)

通信保留 B-3 的 5.202、10.403、20.806 GB/s 三个 SENSITIVITY_ONLY 场景。共执行 1,956 个候选片段探针，载荷 32 B 对齐，每片单独计 32 B 头、建立、传输、完成和同步。A1 每片通过原生写完成才允许下一次发送。A2、A3 与 E2 的链路服务独立测算，未把未证实的本地接收时间当作零。原共享端口饱和、拒绝重试和重复 ID 测试通过。

按原 CREDIT_FREE 和下一次同槽 CREDIT_ALLOCATE 检查 A3，按原输出归集完成与下次归集开始检查 E2。每档分别检查 120 与 31 个可观察的复用期限。假设链路同步即最早可能的收讫时刻，最慢档的最小剩余时间分别为 21.112 ns 和 3,760.328 ns。比每个复用期限再晚 1 ps 均被检测为非法。没有下一次复用的最后片段不计入这项检查。未证明 GPU 能及时消费，2 槽释放也未改为等待外部 ACK。

B-3 统一管理 GPU.shared、栈基底、控制器、CA、DQ/TSV 和逻辑 staging。原生域独占 ACT、PRE、刷新及本地 S0/L32。Mode A 不重复收费完整 GPU 算子访存。端点请求没有作为真实 CA 命令进入原生仲裁，因此无法给出刷新期间共享争用的精确结论。

[链路分片](communication_fragments.csv) · [三档服务](communication_sensitivity.csv) · [复用余量](consumer_deadline_bounds.csv) · [通信准入](communication_closure.json)

## 8　系统时序与复现

L1 使用独立准备的输入，重跑原 GPU、链路、ATT、EXP 与转换子链，和 run01 一致。新端点只做局部验证。L2 单层缺物理端点和 GPU 时间模型，L3 的 K1-00、L4 的 K2–K6、L5 扩围均未获准启动。时间只保留 PARTIAL_KNOWN_TIMING、SYMBOLIC_TIMING 和 BLOCKED。资源与时延表的空单元表示未执行。[分级记录](full_system_timing_validation_v2.json) · [时延空值表](baseline_timing_results_v2.csv) · [资源空值表](baseline_resource_statistics_v2.csv)

![批次覆盖与阻塞](figures/08.png)

保留原两轮各 230 项历史测试、FINAL 的 135 项证据、run01 的 76 项复现证据与全部原失败记录。新增两次独立执行的 {rep['matches']} 份确定性输出逐字节一致，主机时间、RSS 与 I/O 分列。长组 2,226 行的原生压力测试单独执行一次。原测试中 46 行的详细、快速模式及三个长度的有限协议均独立复验。源仓库 HEAD、工作区和已有未跟踪目录、原始 GPU、正式分类、E3、物理部署、run01 和旧构建的前后清单一致。

在结果目录执行 §bash reproduce.sh --verify§ 可校验发布包。执行 §bash reproduce.sh§ 将在同一工程下新建独立 replay02 目录，使用已有 CPU 虚拟环境、Arrow、C++ 编译器及保留的 1B / run01 构建。包含两套复验和一次长组原生压力测试。不会自动采集 GPU。快速模式通过脚本显式启用。

[复现入口](reproduce.sh) · [回归结果](regression_results.json) · [独立复验](deterministic_reproduction.json) · [源码保护](source_protection.json) · [校验清单](artifact_checksums.sha256)

![平台冻结状态](figures/10.png)

## 9　提交研究者决定

1. **EXP 端口与信用。** 建议先核实已有 BG0 两槽能否寻址，以及原子广播前是否存在合法的 I0 增量写接口。要求提供端口占用、冲突仲裁和晚确认时序。若不能证明，再评审上文的容量下界。本轮不申请默认扩容。
2. **ATT 跨 Context 语义。** 建议优先确认显式的 GPU 保留与按需交付规则、输出接收方及控制存储。必须解释严格阻塞的图边界内如何处理同片四个 Context 和输出槽回收。未经核实，保持当前图和 PU。
3. **计时依据。** 建议按缺失清单优先安排 67,736 次冷输入转换和 46,080 次 QKV/KV 打包所对应的形状，连同索引和窄权重转换一并校验。另留独立样本，核实链路接收和刷新仲裁。任何条件扫描应由研究者明确赋值并单独登记。
4. **冻结范围。** 建议只接受局部快速模式的受限结论。维持功能级、条件时序、论文及 PIPE-EXP 的 NO_GO，等待下一步指令。
"""
 md('SYS-EXP-00C_run02_report.md',doc)
if __name__=='__main__':run()
