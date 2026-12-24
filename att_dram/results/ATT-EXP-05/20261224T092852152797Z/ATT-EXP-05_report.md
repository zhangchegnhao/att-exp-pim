# ATT-EXP-05　共享、供数与归约感知的 Head–Token 映射

批次 `20261224T092852152797Z`　·　单 PCH 事件模拟　·　候选硬件评估

**建议采用校准静态表 M6。** 12 个完整层对照中，联合搜索相对 M6 的几何平均加速比为 0.9871×。最佳收益出现在 512 Token 的 MQA，最大损失出现在 128 Token 的 GQA-8。优先保留高共享比例下的 T8 复用能力，并将复杂搜索留作离线分析。

## 1. 实验背景

在单 PCH 上为一层自回归 Attention 分配 KV 页、Head 批次和归约资源。查询向量已就绪，历史 KV 已驻留。目标是从任务释放到最后一个归一化结果离开 PCH 的周期数。系统级请求路由、Prefill 生成、Expert、MLA、GPU 传输和层间依赖均在边界外。

本批次有 1,883 个去重后的静态联合事件点，每点还有独立的本地对照。另有 29 组连续追加和 32 组同硬件布局配对。相同计划共用一次确定性测量。图表取自该批次的 CSV。全文周期为 500 MHz PU 周期，带宽单位为 B/周期，容量使用二进制 KiB。



## 2. 前期实验发现

00 的 FP64 参考及容差用于数值门禁。01 在 8 B/周期抽象供数下，Fixed、T4、S4 为 8238、2120、2952 周期，T4 与 S4 都只读 16 KiB。02 的 32 Token 对照中，D/E 的 QK 均为 1349，PV 为 1472/1359。03 的 A/D 同一任务为 50077/49680。04 的 4、8、16 Bank 本地结果为 50015、49648、50406，16 Bank 下 R0/R3 为 52478/51457。上述行均从历史配置重算并断言。00 仅有原始结果表，历史凭据以各自 manifest 为准。

[calibration](raw/calibration.csv)



## 3. 联合映射研究动机

共享组越大，一次扫描可服务的查询越多。但受 RF 上限约束，超过 T8 仍会再次读取同一份 KV。把一组分散到更多 Bank 会产生更多局部状态，且同一条命令流上的列访问仍要排队。因而分别记录本地完成、最终输出、控制传输与 Host 决策耗时。基准是离线调过的 M6，同时报告每个工作负载中表现最好的已测方法。



## 4. 当前 Att-DRAM 硬件配置

1 Rank、1 PCH、4 BG × 4 Bank，每 Bank 模型容量 16 MiB。16 路 FP16 乘、固定树、FP32 累加，每次读取 32 B 操作数，4 个交织点积位置/Head。A 架构单 Block Context，32 Token/块，Bank 2 路 FP32 FMA 与 QK/PV 共享发射。BG 共享 Softmax、2 路 EXP 与 Gamma 队列，128 bit 共享总线。R0 将局部状态传到 PCH 的 4 路 SRNU，4 个输入槽、4 个归约上下文、256 bit 链路，倒数乘向量，128 bit 输出。主试验 D、T8 上限、S0、单流。单独标明变更的实验才改变预算。

实际生效值按 05 硬件和每点计划覆盖历史默认值。PU 的 8 B/周期为 01 抽象配置，联合模拟的本地输入为 32 B/周期，返回口另行建模。见 [解析配置](resolved_config.json) 和 [最终候选](final_att_dram_candidate.yaml)。



## 5. DRAM 供数拓扑重新验证

Bank 维护独立行缓冲、开关行期限、列访问和 PU 锁存器。每 BG 共享 Softmax 和状态路由。S0 共用一个返回口并保留 04 保守命令间隔。S1 每 BG 一个返回口，S2 每 Bank 一个。三者共用 Rank 命令流、16 个在途名额、ACT/PRE、tFAW=39 tCK 及刷新窗口。tCK=769 ps，tREFI/tRFC=5070/456。S1/S2 对同 BG 和跨 BG 的 tCCD、tRRD 分别用 4 和 2 tCK。S0-short 只改变长短间隔，仍共享返回口。命令是普通 RD/WR，未给内部 MAC 指令假定外部总线带宽。

每点流式读 4096 个 32 B 字。108 组合法组合经原 IDRAM 检查，并逐口检查重叠。下表固定 16 Bank、4 BG。aggregate 和 per_bank 分别为总带宽与均摊带宽，command_util 是命令占用比例。timing_stall 和 return_stall 按列命令期限计等待，不能直接相加还原总时间。回放只检查时序合法性。S1/S2 的片内布线、功率和真实控制器吞吐仍待实证。

| supply | link | ports | aggregate | per_bank | command_util | timing_stall | return_stall |
|---|---|---|---|---|---|---|---|
| S0 | 4 | 1 | 3.256 | 0.2035 | 0.04745 | 5303.41 | 24189.66 |
| S0 | 8 | 1 | 5.714 | 0.3571 | 0.07877 | 4723.20 | 10200.78 |
| S0 | 16 | 1 | 9.216 | 0.576 | 0.1235 | 4617.85 | 2928.35 |
| S0 | 32 | 1 | 12.6 | 0.7872 | 0.1663 | 4429.44 | 0 |
| S1 | 4 | 4 | 9.828 | 0.6143 | 0.1302 | 1703.72 | 3803.86 |
| S1 | 8 | 4 | 14.79 | 0.9246 | 0.1928 | 1561.84 | 884.7 |
| S1 | 16 | 4 | 17.76 | 1.11 | 0.231 | 1668.73 | 0 |
| S1 | 32 | 4 | 18.53 | 1.158 | 0.2412 | 1642.58 | 0 |
| S2 | 4 | 16 | 14.79 | 0.9241 | 0.1924 | 1523.00 | 0 |
| S2 | 8 | 16 | 16.85 | 1.053 | 0.2183 | 1613.75 | 0 |
| S2 | 16 | 16 | 17.76 | 1.11 | 0.231 | 1668.73 | 0 |
| S2 | 32 | 16 | 18.53 | 1.158 | 0.2412 | 1642.58 | 0 |

[supply_topology_validation](raw/supply_topology_validation.csv) · [trace_replay](raw/trace_replay.csv) · [供数成本表](cost_tables/supply.csv)



## 6. Bank 扩展瓶颈

单 KV 组，G=4，L=1024，紧凑放置，每口 16 B/周期。gain 为相对上一个 Bank 档位的时间降幅，efficiency 为相对单 Bank 加速比除以 Bank 数。local_only 禁用跨 Bank 传输并在局部状态就绪时释放，increment 包含反压改变本地执行时间的影响。tail 只量最后一个局部状态出现后至输出的时间。

| supply | n | bg | local_only | cycles | gain | efficiency | consumed_bw | increment | tail |
|---|---|---|---|---|---|---|---|---|---|
| S0 | 1 | 1 | 108737 | 108995 | — | 1 | 4.81 | 258 | 238 |
| S0 | 2 | 1 | 61318 | 61690 | 0.434 | 0.8834 | 8.499 | 372 | 352 |
| S0 | 4 | 1 | 50015 | 50399 | 0.183 | 0.5407 | 10.4 | 384 | 364 |
| S0 | 8 | 2 | 49648 | 50402 | -5.952e-05 | 0.2703 | 10.4 | 754 | 754 |
| S0 | 16 | 4 | 50406 | 52478 | -0.04119 | 0.1298 | 9.991 | 2072 | 2072 |
| S0-short | 1 | 1 | 108737 | 108995 | — | 1 | 4.81 | 258 | 238 |
| S0-short | 2 | 1 | 61318 | 61690 | 0.434 | 0.8834 | 8.499 | 372 | 352 |
| S0-short | 4 | 1 | 50015 | 50399 | 0.183 | 0.5407 | 10.4 | 384 | 364 |
| S0-short | 8 | 2 | 49648 | 50402 | -5.952e-05 | 0.2703 | 10.4 | 754 | 754 |
| S0-short | 16 | 4 | 50406 | 52478 | -0.04119 | 0.1298 | 9.991 | 2072 | 2072 |
| S1 | 1 | 1 | 108737 | 108995 | — | 1 | 4.81 | 258 | 238 |
| S1 | 2 | 1 | 61318 | 61690 | 0.434 | 0.8834 | 8.499 | 372 | 352 |
| S1 | 4 | 1 | 50015 | 50399 | 0.183 | 0.5407 | 10.4 | 384 | 364 |
| S1 | 8 | 2 | 48467 | 49269 | 0.02242 | 0.2765 | 10.64 | 802 | 792 |
| S1 | 16 | 4 | 48848 | 51016 | -0.03546 | 0.1335 | 10.28 | 2168 | 2168 |
| S2 | 1 | 1 | 108737 | 108995 | — | 1 | 4.81 | 258 | 238 |
| S2 | 2 | 1 | 60317 | 60688 | 0.4432 | 0.898 | 8.639 | 371 | 351 |
| S2 | 4 | 1 | 48702 | 49121 | 0.1906 | 0.5547 | 10.67 | 419 | 399 |
| S2 | 8 | 2 | 47789 | 48619 | 0.01022 | 0.2802 | 10.78 | 830 | 830 |
| S2 | 16 | 4 | 48309 | 50261 | -0.03377 | 0.1355 | 10.43 | 1952 | 1952 |

以最短测量时间的 105% 内最少 Bank 数定义本实验的 N_sat。下表列为每口带宽。单口长短时序对照有助于区分时序变化与返回通路分离的贡献。扩展结论局限于这组长度和 G。

| supply | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| S0 | 2 | 4 | 4 | 4 |
| S0-short | 2 | 4 | 4 | 4 |
| S1 | 4 | 4 | 4 | 4 |
| S2 | 2 | 4 | 4 | 4 |

[scaling_efficiency](raw/scaling_efficiency.csv) · [saturation](raw/saturation.csv) · [bank_scaling](raw/bank_scaling.csv) · [timing_control](raw/timing_control.csv)

![Fig. 1](figures/fig01_bank_scaling.png)

[图 1 数据](figures/fig01_bank_scaling.csv) · [SVG](figures/fig01_bank_scaling.svg)

## 7. MHA、GQA 与 MQA 工作负载特征

G=Hq/Hkv，Head h 读取第 ⌊h/G⌋ 组。单请求有效 MAC 为 2HqLd，FP16 历史容量为 4HkvLd B。下表是 Hq=32、d=128、L=128 完整层。logical_reads 含批次重读。单 KV 组扫描与完整层分别标记，单组 G=1 仅表示单头。

| label | hq | hkv | G | mode | useful_macs | logical_kv | allocated_B | logical_reads | read_bytes |
|---|---|---|---|---|---|---|---|---|---|
| MHA | 32 | 32 | 1 | 1 | 1048576 | 2097152 | 2097152 | 2097152 | 2097152 |
| GQA-2 | 32 | 16 | 2 | 2 | 1048576 | 1048576 | 1048576 | 1048576 | 1048576 |
| GQA-4 | 32 | 8 | 4 | 4 | 1048576 | 524288 | 524288 | 524288 | 524288 |
| GQA-8 | 32 | 4 | 8 | 8 | 1048576 | 262144 | 262144 | 262144 | 262144 |
| GQA-16 | 32 | 2 | 16 | 8 | 1048576 | 131072 | 131072 | 262144 | 262144 |
| MQA | 32 | 1 | 32 | 8 | 1048576 | 65536 | 65536 | 262144 | 262144 |

[workload_characterization](raw/workload_characterization.csv) · [shape](raw/shape.csv)

![Fig. 2](figures/fig02_workload.png)

[图 2 数据](figures/fig02_workload.csv) · [SVG](figures/fig02_workload.svg)

## 8. Head–Token 物理映射

每个请求、KV 组有独立的有序 Bank 表，页由请求、KV 和全局块号唯一索引。Bank b 属于 BG ⌊b/4⌋，组内号 b mod 4。物理地址为 b×16 MiB 加页首偏移和页内偏移，行长 1024 B，列宽 32 B。每页 K 在前、V 在后，V 首址比 K 高 64d B。D 的 V 按 16 Token 转置，E 的 V 按 Token 连续。每个分片只生成一个局部状态/有效查询头。下图数字为页数，颜色按各面板独立归一化。

[全量计划及硬件](mapping_plans/all.json) · [逐页地址](raw/kv_placement.csv)

![Fig. 3](figures/fig03_mapping.png)

[图 3 数据](figures/fig03_mapping.csv) · [SVG](figures/fig03_mapping.svg)

## 9. Token Sharding

长度为 L 的组有 K=⌈L/32⌉ 页。循环分片对页 k 取有序表第 k mod N 项，连续分片取第 ⌊kN/K⌋ 项。空 Bank 不生成状态。连续追加优先沿用末页所在 Bank，容量用尽才按原顺序扩展。新页调整只改变以后分配的完整页。覆盖位图仅用于验证，硬件用页号与标签。3 Bank、尾页、非整批及动态扩展均有测试。见 [分片表](raw/token_sharding.csv)。



## 10. KV Cache 生命周期与容量

Prefill 决定初始位置。分配 128d B/页，尾页按整页计费。支持的 d 均使页长对齐整行，row_fragment_B 为零，padding_B 记录尾页空洞。每 Bank 先核验已用空间。每 PCH 保留 128 KiB 描述符和 1 KiB 迁移缓冲。页表 16 B/页、组 32 B/组、分配 1 B/Bank 项、调度 16 B/请求及 16 B/Bank。新请求不可别名已有页。代表性容量扫描为 Hq=8、Hkv=2、L=512。

| capacity | n | bg | allocated_B | padding_B | meta_B | cycles |
|---|---|---|---|---|---|---|
| 32768 | 8 | 4 | 524288 | 0 | 864 | 52662 |
| 65536 | 8 | 4 | 524288 | 0 | 864 | 52662 |
| 131072 | 8 | 4 | 524288 | 0 | 864 | 52662 |
| 262144 | 8 | 4 | 524288 | 0 | 864 | 52662 |

有 1 次候选或场景因预算拒绝，保留原因。动态序列计入新表项传输、K/V 追加、可见性、旁路、排空。迁移必须在旧状态释放后执行。[capacity_rejections](raw/capacity_rejections.csv) · [bank_allocation](raw/bank_allocation.csv)



## 11. Sharing-aware 成本模型

每组逻辑读取 4Ld⌈G/R⌉ B，尾批效率 G/(R⌈G/R⌉)。理想匹配带宽 32/R B/周期。Sharing_Cost 按 G、R、d、有效 Token、16 Lane 和上下文上限调用 01 发射模型，统计 QK/PV 计算、RAW 和对齐传输。按真实页聚合到 Bank，计算项取最大 Bank 服务。端口等待、压回、Gather 和动态 VTB 的精确时间留给联合执行。见 [共享表](cost_tables/sharing.csv)。



## 12. Supply-aware 成本模型

对每个候选累加 Bank 流量。S1 另取最忙 BG，S0 另取整 PCH。用相应负载除以口宽，加入共享列命令间隔、E 的 Gather 端口及实测流式带宽项，取最大值。按拓扑和口宽匹配，以 10×Bank 数差加 BG 数差选择最近的流式样本。Softmax 用峰值 BG 的 MAC/(4d) 近似。estimate_lower_bound 是资源服务估计，含非理想计算项，不能用作严格数学下界。未将流式峰值直接当作实际 Attention 吞吐。



## 13. Reduction-aware 成本模型

离线调用 04 Reduction_Cost 的外部到达模式，按非空 Bank、BG、批次、维度、路径、链路和有限队列建表。到达差按计算负载量化到 0/64/256 周期，非整批分解为二次幂查表。每个 Head 有 N 个非空分片时需 N−1 次合并。d=128 时状态为 520 B，逐跳另计包头和拍填充。服务项取 PCH 拍数、平均 BG 拍数、SRNU 运算/4 和归一化服务/上下文数的最大值，尾部取最大表值。真实联合模拟保留到达次序和反压。见 [归约表](cost_tables/reduction.csv)。



## 14. S²R-Mapping 算法

按可用 Bank、BG、分片和合法 T 枚举。逐组扩展有序轮转表，按 Bank 峰值、平方和、BG 峰值、平方和及容量压力排序，相同占用向量合并。贪心保留 1 条，有限搜索保留 3 条。给定硬件决定 D/E 与 R0/R3。搜索不允许切换已有物理布局。多组共享资源按全局负载重算。

令 C、B、S、U、F 分别为计算、供数、Softmax、归约服务和尾部。特征为 [max(C,B,S,U), min(C,B), S, U, max(0,C−B), F]。拟合相对残差，向初始系数施加 0.1 正则，系数下界 0.01。实得系数为 1.1045, 0.40602, 0.11994, 0.01, 0.018494, 0.62143。预测前三名中距最低预测 8% 内优先少状态流量，再比读取量和预测时间。测试真值不参与该过程。



## 15. 算法伪代码及复杂度

```text
if resident
    pin all extents and enumerate supported temporal widths
else
    for bank count, group count, shard policy
        expand requests and KV groups in order
        discard illegal paths and keep W distinct load vectors
        materialize legal pages and head batches
score candidates using the three offline profiles
choose low-traffic near-tie among the first three
schedule within release cohorts and simulate the chosen plan
```

设几何组合数 J，组总数 K，轮转分支 V，宽度 W，物理 Bank 数 B，候选 P，页数 Q，查询头总数 H。含路径复制的分配时间上界 O(JK WV (B+K+log(WV)))，特征与排序在固定查表规模下约 O(P(Q+H+log P))。存储 O(P(Q+KB)+WV(K+B)) 加成本表。离线联合模拟另计。每个请求内首次申请 PCH 槽按 Head 顺序，提前到达的状态继续占上游槽，已经开启的 Head 允许按到达流式合并。



## 16. 强基线实现

M0 使用 16 Bank 固定循环和最高 T4，各组同起点。M1 从可行的最小分片开始分散 KV 组。M2 用所有 Bank 分片。G 固定 4 Bank，HT 取 max(1,16/Hkv) 的整数部分。M3 按 MHA/GQA/MQA 分别选 1/4/16。M4 只用共享特征，M5 加供数。M6 在 L=96 的完整层上分 Hkv 用联合仿真选固定循环、紧凑或分散 BG 及可行 T4/T8，原样迁移到 L=128/512。Greedy 与 Proposed 共用全部成本特征。各方拥有相同 T8 能力，历史规则 M0 自限 T4。

[固定策略实测](raw/fixed_mapping.csv) · [M6 训练](raw/static_training.csv)

![Fig. 4](figures/fig04_fixed.png)

[图 4 数据](figures/fig04_fixed.csv) · [SVG](figures/fig04_fixed.svg)

## 17. 小规模最优搜索

Hq=4/8/16，单组，L=65，可用 2/4/8 Bank。每个问题都枚举与该次 Proposed 相同的合法候选，包括可能存在空分片的较大 N。对轮转和宽度 3 规范化之后的 682 个候选逐一取真实联合时间的最小值。该参考只覆盖约定的候选集合。没有穷举任意地址排列或跨请求调度。离线开销见第 28 节。



## 18. 功能回归与模型校准

78 项门禁与 76 条 FP64 对照均通过，最大绝对误差 0.0001708，最大相对 L2 0.0001679。从页地址构造数据，沿 00 局部树和联合事件归约次序检查结果。覆盖 MHA/GQA/MQA、T1 至 T8、D/E、两种分片、R0/R3、3 Bank、短尾、双请求和追加。其余性能点逐项验证标识、覆盖、MAC、归约数、资源释放，无逐点 FP64 声明。

开发中曾遇到多个 KV 组抢占有限 PCH 槽后无法排空。修复后增加 Hq=32、Hkv=8、L=96、4 Bank 跨 4 BG、1/4 槽两组回归。另有三拓扑单信用压力测试。有限通过不提供任意到达下的无死锁或无饥饿证明。

| trace | commands | events | cycles |
|---|---|---|---|
| joint_S0 | 4706 | 23834 | 14463 |
| joint_S1 | 4699 | 23834 | 14190 |
| joint_S2 | 4699 | 23834 | 14187 |
| joint_shared_short | 4706 | 23834 | 14463 |

[functional_regression](raw/functional_regression.csv) · [calibration](raw/calibration.csv) · [联合事件](traces/joint_S0.csv) · [DRAM 命令](traces/dram_S0.csv)



## 19. 主实验结果

同为 S0、16 B/周期、T8-capable、D、R0，固定 Hq=32 和 d=128。下表为完整层周期。每个 L、G 内的 MAC、物理预算、预分配 KV 字节和通信路径均相同。speedup=M6 时间/方法时间，按 12 点等权几何平均，超过 1 表示更快。with_descriptor 在启动前按 16 B/周期串行传输完整表。后续已驻留的请求只需变更部分控制信息。

| length | G | Greedy | M0 | M1 | M2 | M3 | M4 | M5 | M6 | Proposed |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 200826 | 197910 | 200826 | 200688 | 200826 | 200826 | 200826 | 200750 | 200826 |
| 128 | 2 | 101454 | 99204 | 101454 | 100791 | 100775 | 256330 | 101454 | 100791 | 101454 |
| 128 | 4 | 52323 | 50545 | 50763 | 51399 | 51408 | 206331 | 52435 | 51408 | 52323 |
| 128 | 8 | 31394 | 50545 | 29671 | 29895 | 31394 | 198246 | 31394 | 27337 | 31394 |
| 128 | 16 | 31967 | 50545 | 68296 | 31753 | 32053 | 197863 | 31967 | 31753 | 31967 |
| 128 | 32 | 31880 | 50545 | 90071 | 31880 | 31880 | 197984 | 31880 | 31880 | 31880 |
| 512 | 1 | 802299 | 802380 | 802299 | 802380 | 802299 | 802299 | 802299 | 802574 | 802299 |
| 512 | 2 | 401996 | 401461 | 401996 | 401461 | 401720 | 1024714 | 401996 | 401691 | 401996 |
| 512 | 4 | 202472 | 201630 | 199309 | 201630 | 201780 | 827329 | 203097 | 201780 | 202472 |
| 512 | 8 | 106035 | 201630 | 115439 | 118205 | 106035 | 792554 | 106035 | 101145 | 106035 |
| 512 | 16 | 110480 | 201630 | 276020 | 118205 | 110191 | 794688 | 111004 | 111022 | 110480 |
| 512 | 32 | 110472 | 201630 | 365075 | 118205 | 118205 | 802380 | 118205 | 117274 | 110472 |

| method | speedup | wins | ties | losses | worst | best | descriptor_speedup |
|---|---|---|---|---|---|---|---|
| Greedy | 0.9871 | 3 | 1 | 8 | 0.8708 | 1.062 | 0.9871 |
| M0 | 0.7583 | 6 | 0 | 6 | 0.5016 | 1.017 | 0.7584 |
| M1 | 0.7137 | 3 | 0 | 9 | 0.3212 | 1.013 | 0.7138 |
| M2 | 0.9742 | 5 | 3 | 4 | 0.8557 | 1.001 | 0.9742 |
| M3 | 0.9839 | 3 | 3 | 6 | 0.8708 | 1.008 | 0.9839 |
| M4 | 0.258 | 1 | 0 | 11 | 0.1276 | 1 | 0.2581 |
| M5 | 0.9807 | 2 | 1 | 9 | 0.8708 | 1 | 0.9807 |
| M6 | 1 | 0 | 12 | 0 | 1 | 1 | 1 |
| Proposed | 0.9871 | 3 | 1 | 8 | 0.8708 | 1.062 | 0.9871 |

S²R 相比 M6 为 3 胜、1 平、8 负，几何平均 0.9871×，计入控制为 0.9871×。Greedy 与 S²R 在这 12 点选择的物理计划 ID 全部相同。相对 M0 的提升主要见于能用 T8 的大共享组，M0 在短 MHA 和较小 G 反而领先。M6 已具备同一复用能力，额外搜索没有产生稳定收益。

[ssr_mapping_performance](raw/ssr_mapping_performance.csv) · [main_summary](raw/main_summary.csv) · [mapping_baseline_comparison](raw/mapping_baseline_comparison.csv)

![Fig. 5](figures/fig05_ssr.png)

[图 5 数据](figures/fig05_ssr.csv) · [SVG](figures/fig05_ssr.svg)

## 20. MHA、GQA 与 MQA 差异化映射

下表 selected_n 和 selected_bg 是每 KV 组的分配上限。best 为九个方法中实测最短者，同周期仅列一个。regret 使用该组最快周期作分母。MHA 有足够独立组，L=512 时单 Bank/组的 802299 周期略优于 M6 两 Bank 的 802574。L=128 时对应为 200826 与 200750，M0 为 197910。仅凭 MHA 类型无法唯一确定 N。

| length | attention | selected_n | selected_bg | mode | cycles | M6 | speedup | best | best_n | best_bg | best_cycles | regret |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | MHA | 1 | 1 | 1 | 200826 | 200750 | 0.9996 | M0 | 16 | 4 | 197910 | 0.01473 |
| 128 | GQA-2 | 1 | 1 | 2 | 101454 | 100791 | 0.9935 | M0 | 16 | 4 | 99204 | 0.02268 |
| 128 | GQA-4 | 2 | 2 | 4 | 52323 | 51408 | 0.9825 | M0 | 16 | 4 | 50545 | 0.03518 |
| 128 | GQA-8 | 4 | 1 | 8 | 31394 | 27337 | 0.8708 | M6 | 2 | 2 | 27337 | 0.1484 |
| 128 | GQA-16 | 4 | 2 | 8 | 31967 | 31753 | 0.9933 | M2 | 16 | 4 | 31753 | 0.00674 |
| 128 | MQA | 4 | 4 | 8 | 31880 | 31880 | 1 | M2 | 16 | 4 | 31880 | 0 |
| 512 | MHA | 1 | 1 | 1 | 802299 | 802574 | 1 | M1 | 1 | 1 | 802299 | 0 |
| 512 | GQA-2 | 1 | 1 | 2 | 401996 | 401691 | 0.9992 | M0 | 16 | 4 | 401461 | 0.001333 |
| 512 | GQA-4 | 2 | 2 | 4 | 202472 | 201780 | 0.9966 | M1 | 1 | 1 | 199309 | 0.01587 |
| 512 | GQA-8 | 4 | 1 | 8 | 106035 | 101145 | 0.9539 | M6 | 2 | 2 | 101145 | 0.04835 |
| 512 | GQA-16 | 8 | 4 | 8 | 110480 | 111022 | 1.005 | M3 | 4 | 1 | 110191 | 0.002623 |
| 512 | MQA | 8 | 4 | 8 | 110472 | 117274 | 1.062 | Greedy | 8 | 4 | 110472 | 0 |

GQA-8 在两个长度均偏好 M6 的两 Bank 跨两 BG。MQA 的 L=128 只有 4 个有效块，分配 16 Bank 也只有 4 个非空分片。L=512 时 8 Bank 的本地时间 99807 比 M6 的 112571 少 12764 周期，增量归约从 4703 升至 10665，净省 6802。继续扩到 16 Bank，归约增量升至 17530，总时间变为 118205。GQA-16、L=512 的 M3 也略快于联合搜索。

同一硬件内再比较 S1/S2、L=128。两种拓扑下 GQA-8 仍然是 M6 领先。S1 的 MHA 可略受益，S2 则相反。独立返回口的数量和物理成本不能归入算法加速。

| supply | G | M3 | M6 | Proposed |
|---|---|---|---|---|
| S1 | 1 | 193730 | 194570 | 193730 |
| S1 | 4 | 49828 | 49828 | 51000 |
| S1 | 8 | 30910 | 26212 | 30910 |
| S1 | 32 | 31343 | 31343 | 31343 |
| S2 | 1 | 193297 | 192852 | 193297 |
| S2 | 4 | 49190 | 49190 | 50486 |
| S2 | 8 | 30426 | 26079 | 30426 |
| S2 | 32 | 31343 | 31343 | 31343 |

真实模型形状取自项目 configs/qwen3_30b_a3b.yaml，Qwen3-30B-A3B 为 32/4/128。全部 Token 与到达序列均为合成。MHA 和 MQA 使用显式合成形状。未引入缺少本地配置的模型或真实推理 Trace。扩展形状覆盖 Hq=8/16/32/64 与 d=64/128/256 的 MHA、GQA-4 和 MQA，见 [shape](raw/shape.csv) · [representative_models](raw/representative_models.csv) · [topology_main](raw/topology_main.csv)。

![Fig. 13](figures/fig13_adaptation.png)

[图 13 数据](figures/fig13_adaptation.csv) · [SVG](figures/fig13_adaptation.svg)

![Fig. 24](figures/fig24_models.png)

[图 24 数据](figures/fig24_models.csv) · [SVG](figures/fig24_models.svg)

## 21. Bank 与 BG 分配分析

在 16 B/周期、G=4、L=1024，S0 从 4 到 8 Bank 的本地收益仅 367 周期，归约增量多出 370，最终多用 3 周期。S0-short 在该档完全相同。S1、S2 的 8 Bank 最快，分别为 49269、48619，仍只比各自 4 Bank 快约 2.2%、1.0%。微基准的流式吞吐和真实依赖下的消费带宽有差别。图 6 和图 7 展示模型选择，图 10 为扫参实测最短值，两者须分开读。

| supply | link | n | bg | mode | cycles | consumed_bw | increment |
|---|---|---|---|---|---|---|---|
| S0 | 4 | 4 | 1 | 8 | 39339 | 3.332 | 938 |
| S0 | 8 | 4 | 1 | 8 | 22887 | 5.727 | 938 |
| S0 | 16 | 4 | 1 | 8 | 15396 | 8.513 | 830 |
| S0 | 32 | 8 | 2 | 8 | 12231 | 10.72 | 2420 |
| S1 | 4 | 16 | 4 | 8 | 37858 | 3.462 | 2272 |
| S1 | 8 | 16 | 4 | 8 | 22802 | 5.748 | 2530 |
| S1 | 16 | 16 | 4 | 8 | 14968 | 8.757 | 2675 |
| S1 | 32 | 8 | 2 | 8 | 12185 | 10.76 | 2452 |
| S2 | 4 | 4 | 1 | 8 | 37011 | 3.541 | 938 |
| S2 | 8 | 4 | 1 | 8 | 21916 | 5.981 | 938 |
| S2 | 16 | 16 | 4 | 8 | 14882 | 8.807 | 2699 |
| S2 | 32 | 8 | 2 | 8 | 12185 | 10.76 | 2452 |

G=8、L=256 时各档最快均为 T8，最短时间对应的 Bank 数随链路与分离条件变化。长序列单组 G=4 在 L=131072 时，选择 8 Bank 为 6338933 周期，M0 为 6417191。所有 16 个长度均执行完整事件，无比例外推。短序列分配更多 Bank 可能只增加空索引。

[sequence_length_sensitivity](raw/sequence_length_sensitivity.csv) · [bg_allocation](raw/bg_allocation.csv) · [supply_resource_utilization](raw/supply_resource_utilization.csv) · [supply_choices](raw/supply_choices.csv)

![Fig. 6](figures/fig06_bank_policy.png)

[图 6 数据](figures/fig06_bank_policy.csv) · [SVG](figures/fig06_bank_policy.svg)

![Fig. 8](figures/fig08_utilization.png)

[图 8 数据](figures/fig08_utilization.csv) · [SVG](figures/fig08_utilization.svg)

![Fig. 10](figures/fig10_supply.png)

[图 10 数据](figures/fig10_supply.csv) · [SVG](figures/fig10_supply.svg)

![Fig. 12](figures/fig12_length.png)

[图 12 数据](figures/fig12_length.csv) · [SVG](figures/fig12_length.svg)

## 22. T4 与 T8 选择分析

单组 G=8、4 Bank、128 Token。T8 硬件运行 T4 仍需完整 T8 容量。改用 T8 后读取和扫描次数减半，最终时间从 13355 降至 8537，状态物理总量保持 34304 B。归约可能因到达更集中而改变排队。

| max_heads | mode | cycles | read_bytes | raw_stall | batch_eff | pcontext_wait | tail | hw_storage_B |
|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 49794 | 524288 | 0 | 1 | 0 | 261 | 356976 |
| 4 | 2 | 25078 | 262144 | 0 | 1 | 0 | 366 | 356976 |
| 4 | 4 | 13355 | 131072 | 0 | 1 | 0 | 522 | 356976 |
| 8 | 1 | 49794 | 524288 | 0 | 1 | 0 | 261 | 474016 |
| 8 | 2 | 25078 | 262144 | 0 | 1 | 0 | 366 | 474016 |
| 8 | 4 | 13355 | 131072 | 0 | 1 | 0 | 522 | 474016 |
| 8 | 8 | 8537 | 65536 | 0 | 1 | 3989 | 1185 | 474016 |

每 Bank 的字节和独立点积槽数如下。Query RF 按 01 双缓冲，运行状态、块输出和每头权重按实际预留计。

| physical_contexts | query_rf | weight_rf | scores | scalars | outputs | running | dots | accum | context_tags | physical_bank |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 2048 | 256 | 512 | 32 | 2048 | 2080 | 16 | 64 | 128 | 11643 |
| 8 | 4096 | 512 | 1024 | 64 | 4096 | 4160 | 32 | 128 | 256 | 18830 |

每 Bank 固定 16640 B Running State 可放 8 条 T4 流或 4 条 T8 流。下表请求数不同，比较吞吐和可并发数。RF 与其他资源仍不同，不能称等总面积。T4-only 在多请求容量优先时有保留价值。

| max_heads | batch | cycles | mean_latency | req_per_Mcycle | hw_storage_B |
|---|---|---|---|---|---|
| 4 | 8 | 58426 | 56566 | 136.9 | 604272 |
| 8 | 4 | 18512 | 17254.75 | 216.1 | 685984 |

非二次幂下 G=5、6 的 T4 尾批效率为 62.5%、75%，L=256 均读 262144 B，周期分别为 25256、25489。形状选择和实际端口消耗见 [sharing_ratio_sensitivity](raw/sharing_ratio_sensitivity.csv) · [temporal_mode_selection](raw/temporal_mode_selection.csv) · [context_capacity_sensitivity](raw/context_capacity_sensitivity.csv) · [iso_running](raw/iso_running.csv)。

![Fig. 7](figures/fig07_temporal.png)

[图 7 数据](figures/fig07_temporal.csv) · [SVG](figures/fig07_temporal.svg)

![Fig. 9](figures/fig09_traffic.png)

[图 9 数据](figures/fig09_traffic.csv) · [SVG](figures/fig09_traffic.svg)

![Fig. 14](figures/fig14_capacity.png)

[图 14 数据](figures/fig14_capacity.csv) · [SVG](figures/fig14_capacity.svg)

## 23. 多流与动态 Decode

批量 1/2/4/8/16/32，独立页表、到达时刻和状态。均匀为 65 Token，混合循环 33/65/97，错峰间隔 700 周期。hot 集中起点，uneven 限制部分 Bank 剩余容量。另测 2/4 KV 组。请求延迟从释放到全部头输出，等待至首个 QK，吞吐为批量除以从零到最后完成时间。Jain 指数以各请求延迟倒数计算，slowdown 相对于同长度单独执行。样本不足以估计服务 P99。

同一到达批内，FIFO 按请求，rr 按 Head 批次轮转，interleaved 按块，balanced 优先短请求，supply 按 BG 轮转起点，pressure 以 PCH 槽数分波。调度为有限批次预排，后到请求不能提前发射。独立 KV 组只有一个 Head 批次且每 Bank 仅一页时，多种顺序可相同。32 流混合负载如下。

| method | cycles | req_per_Mcycle | mean_latency | max_wait | fairness | max_residency |
|---|---|---|---|---|---|---|
| fifo | 116187 | 275.4 | 82036.56 | 94037 | 0.7541 | 60660 |
| rr | 116187 | 275.4 | 82036.56 | 94037 | 0.7541 | 60660 |
| interleaved | 116187 | 275.4 | 82036.56 | 94037 | 0.7541 | 60660 |
| balanced | 114516 | 279.4 | 71207.84 | 56458 | 0.7326 | 58030 |
| supply | 116187 | 275.4 | 82036.56 | 94037 | 0.7541 | 60660 |
| pressure | 116187 | 275.4 | 82036.56 | 94037 | 0.7541 | 60660 |

短请求优先降低了平均延迟和最大等待，Jain 同时下降。32 流 interleaved 的均匀与热点负载公平性分别为 0.833 与 0.360。没有外部 SLO，故按吞吐、平均延迟、公平性给出非支配集合。32 流硬件预留 2664352 B，未将多流状态摊回单流预算。

补测 8 条请求、129/161/193 Token、集中到同一 BG 的两个 Bank、G=8 分两批 T4。每 Bank 有多个块，轮转可改变服务顺序。rr 总时间最短，短请求优先的平均延迟最低，逐块交错的公平性最高。在单 BG 内供数轮转与逐块交错相同。该补测单列，不进入成本拟合或主表。见 [schedule_contention](raw/schedule_contention.csv)。

| schedule | cycles | mean_latency | max_wait | fairness |
|---|---|---|---|---|
| fifo | 162463 | 91226.88 | 132079 | 0.5476 |
| rr | 161569 | 127218 | 60229 | 0.9643 |
| interleaved | 164537 | 158184.88 | 24875 | 0.9976 |
| balanced | 161967 | 85544 | 125851 | 0.5805 |
| supply | 164537 | 158184.88 | 24875 | 0.9976 |
| pressure | 162818 | 118846 | 79215 | 0.8882 |

迁移试验从 95 Token、单 Bank、G=8 开始，连续 4 步，逐步写入、可见、联合归约、释放，最后排空。schedule 固定旧页并将 T4 提到 T8，其余均为 T4。new 仅改变后续整页。partial 和 full 仅复制需要换 Bank 的页，先预留目标空间，经 1 KiB 缓冲先读后写，阻塞计算直到页表更新。moved 是单方向字节，读写合计为两倍。未改变布局，转换成本为零。表内 total 包含复制及最终排空。

| action | total | attention | append | drain | moved | migration | observed_delta | break_even_estimate |
|---|---|---|---|---|---|---|---|---|
| static | 88283 | 87210 | 554 | 519 | 0 | 0 | 0 | — |
| schedule | 74629 | 73473 | 724 | 432 | 0 | 0 | -13654 | — |
| new | 82449 | 81491 | 556 | 402 | 0 | 0 | -5834 | — |
| partial | 61759 | 57609 | 554 | 402 | 16384 | 3194 | -26524 | 1 |
| full | 50683 | 43130 | 556 | 401 | 32768 | 6596 | -37600 | 1 |

full 在第一步已含 6596 周期迁移，共 17733 周期，低于静态的 20873。按四步平均节省估算也在一步回本。这里起点是单 Bank 热点，不能外推到已经均衡的历史页。默认不做逐步重映射。

[stream_pareto](raw/stream_pareto.csv) · [request_slowdown](raw/request_slowdown.csv) · [stream_groups](raw/stream_groups.csv) · [decode_steps](raw/decode_steps.csv) · [migration_cost](raw/migration_cost.csv) · [migration_ports](raw/migration_ports.csv)

![Fig. 15](figures/fig15_throughput.png)

[图 15 数据](figures/fig15_throughput.csv) · [SVG](figures/fig15_throughput.svg)

![Fig. 16](figures/fig16_balance.png)

[图 16 数据](figures/fig16_balance.csv) · [SVG](figures/fig16_balance.svg)

![Fig. 18](figures/fig18_migration.png)

[图 18 数据](figures/fig18_migration.csv) · [SVG](figures/fig18_migration.svg)

## 24. D/E 布局交互

同一套双路径硬件始终预留 D 的 4 KiB VTB、E 的 4 KiB Gather 和两套控制，4 流预算合计 751520 B。固定 G=4，静态 L=129，动态从 L=95 连续四步，集中映射。下表给出循环和连续部署的最终周期。

| kind | shard | batch | n | D | E |
|---|---|---|---|---|---|
| decode | contiguous | 1 | 1 | 45302 | 43208 |
| decode | contiguous | 1 | 4 | 25946 | 27516 |
| decode | contiguous | 4 | 1 | 185563 | 170194 |
| decode | contiguous | 4 | 4 | 101928 | 95263 |
| decode | cyclic | 1 | 1 | 45302 | 43208 |
| decode | cyclic | 1 | 4 | 23953 | 25588 |
| decode | cyclic | 4 | 1 | 185563 | 170194 |
| decode | cyclic | 4 | 4 | 95220 | 88399 |
| static | contiguous | 1 | 1 | 14704 | 14154 |
| static | contiguous | 1 | 4 | 9069 | 9081 |
| static | contiguous | 4 | 1 | 58551 | 56018 |
| static | contiguous | 4 | 4 | 34928 | 33701 |
| static | cyclic | 1 | 1 | 14704 | 14154 |
| static | cyclic | 1 | 4 | 7789 | 8085 |
| static | cyclic | 4 | 1 | 58551 | 56018 |
| static | cyclic | 4 | 4 | 28881 | 29777 |

循环 4 Bank 下，单流追加 D 更快，四流追加 E 更快。另一组 L=31 起步的 4 Bank 四流压力试验中，D 从 1 槽扩到 4 槽，溢出从 45056 B 降至零，耗时 64598 降至 56932。E 在 2/4/8 KiB 下为 53630/52961/54692。更大的缓冲会改变发射批次和时序。图 17 为各自单路径预算的容量扫描，不能视为严格等面积。未验证 D/E 原位转换。

[iso_layout](raw/iso_layout.csv) · [iso_layout_steps](raw/iso_layout_steps.csv) · [layout_mapping_comparison](raw/layout_mapping_comparison.csv) · [decode](raw/decode.csv)

![Fig. 17](figures/fig17_layout.png)

[图 17 数据](figures/fig17_layout.csv) · [SVG](figures/fig17_layout.svg)

## 25. 归约架构选择

G=8、L=512、T8，紧凑放置。R3 用 BG 内 Bank FMA 二叉树，PCH 折叠各 BG 结果。4 Bank 时 R3 少传状态却多耗 337 周期，出现 144 个累计发射等待周期。16 Bank 时 R3 从 30537 降至 27446，状态流量从 137216 B 降至 84992 B。PCH 收窄至 64 bit 时，R0/R3 为 35715/28610。R0 的 FIFO 只留一个槽会升到 40966。

| n | bg | design | cycles | increment | tail | state_physical | issue_stall |
|---|---|---|---|---|---|---|---|
| 1 | 1 | R0 | 91358 | 298 | 238 | 8576 | 0 |
| 1 | 1 | R3 | 91358 | 298 | 238 | 8576 | 0 |
| 2 | 1 | R0 | 46921 | 432 | 372 | 17152 | 0 |
| 2 | 1 | R3 | 47273 | 784 | 744 | 12800 | 0 |
| 4 | 1 | R0 | 28775 | 938 | 898 | 34304 | 0 |
| 4 | 1 | R3 | 29112 | 1275 | 1235 | 21248 | 144 |
| 8 | 2 | R0 | 27796 | 2204 | 2184 | 68608 | 0 |
| 8 | 2 | R3 | 26917 | 1325 | 1269 | 42496 | 288 |
| 16 | 4 | R0 | 30537 | 5141 | 5141 | 137216 | 0 |
| 16 | 4 | R3 | 27446 | 2050 | 2050 | 84992 | 0 |

增加 R3 单路径预算需 18688 B。对少分片主部署保留 R0。大分片且受限上行可独立评估 R3。双归约加双布局的联合实现没有提供稳定的单位资源收益。

[reduction_resources](raw/reduction_resources.csv) · [reduction_cost](raw/reduction_cost.csv) · [joint_hardware](raw/joint_hardware.csv)

![Fig. 11](figures/fig11_reduction.png)

[图 11 数据](figures/fig11_reduction.csv) · [SVG](figures/fig11_reduction.svg)

## 26. 消融实验

A0 不用三项，A1/A2/A3 分别只用共享、供数、归约，A4/A5/A6 为共享加供数、共享加归约、供数加归约，A7 全开。均保留硬件与联合验证约束，候选池和评估次数一致。关闭共享时用峰值 MAC/16 并移除扫描倍数对供数估计的影响。speedup 相对 A0，字节为 12 点累计值。

| method | speedup | wins | ties | losses | read_B | state_B | mean_n | peak_mean |
|---|---|---|---|---|---|---|---|---|
| A0 | 1 | 0 | 12 | 0 | 62914560 | 1646592 | 4 | 1.333 |
| A1 | 1 | 0 | 12 | 0 | 62914560 | 1646592 | 4 | 1.333 |
| A2 | 1 | 1 | 10 | 1 | 62914560 | 1646592 | 4 | 1.333 |
| A3 | 1 | 4 | 5 | 3 | 62914560 | 1646592 | 4 | 1.333 |
| A4 | 3.801 | 10 | 2 | 0 | 22282240 | 1646592 | 4 | 1.333 |
| A5 | 1 | 4 | 5 | 3 | 62914560 | 1646592 | 4 | 1.333 |
| A6 | 1 | 4 | 5 | 3 | 62914560 | 1646592 | 4 | 1.333 |
| A7 | 3.826 | 10 | 2 | 0 | 22282240 | 1372160 | 3.333 | 1.417 |

A0 与 A1 均选 T1。在此打分和稳定排序下，只看计算或只看单次供数都没有抑制重读。A4 使累计读取量减少 64.6%。A7 相对 A4 的额外几何平均加速为 1.0065×，状态流量少 16.7%。全开还启用近似平局保护，这个小增量无法单独归因于归约表。A0 的时间受 T1 平局顺序影响，不能将对 A0 的优势当作对强基线的优势。

![Fig. 19](figures/fig19_ablation.png)

[图 19 数据](figures/fig19_ablation.csv) · [SVG](figures/fig19_ablation.svg)

## 27. 成本模型准确性

校准 L=64/96，G=1/4/8，宽度 16。验证 L=160，加入 G=2。独立测试 L=225，宽度降为 8，G=1/2/4/8。均为 8 查询头，覆盖三个供数模型。按长度分离，测试未用于拟合或静态调优。评估范围为固定循环候选子集，和 32 头主实验不同。每行 MAE/RMSE 以周期计，MAPE 和 P95 为绝对相对误差比例。按同一长度、G 和拓扑分组，取组内秩相关均值，top3 为前三名中含实际最短者的组比例。

| split | n | cohorts | MAE | RMSE | MAPE | P95 | spearman | top3 | regret | first_regret | worst |
|---|---|---|---|---|---|---|---|---|---|---|---|
| calibration | 90 | 18 | 5434.88 | 7194.39 | 0.1905 | 0.3296 | 0.8742 | 1 | 0.0005874 | 8.018e-05 | 0.01057 |
| test | 120 | 12 | 34756.48 | 44661.87 | 0.335 | 0.5585 | 0.5619 | 0.3333 | 0.01739 | 0.02406 | 0.05353 |
| validation | 120 | 12 | 10781.22 | 13495.38 | 0.2275 | 0.3213 | 0.6957 | 0.6667 | 0.008526 | 0.01852 | 0.02484 |

测试 MAPE 为 33.50%，Top-3 命中率仅 33.33%。近似平局保护把平均选型损失从 2.41% 降至 1.74%，最坏仍有 5.35%。候选间周期接近时，低损失与较差排序可以并存。不能据此宣称模型可精确预测长序列或未知配置。

[data_split](raw/data_split.csv) · [cost_model_accuracy](raw/cost_model_accuracy.csv) · [ranking](raw/ranking.csv) · [prediction_summary](raw/prediction_summary.csv)

![Fig. 21](figures/fig21_prediction.png)

[图 21 数据](figures/fig21_prediction.csv) · [SVG](figures/fig21_prediction.svg)

## 28. Oracle Gap

Gap=(选中周期−候选最短周期)/候选最短周期。9 个问题中 7 个命中最短值，平均 0.0128%，最大 0.0760%。这里只测短序列单组。pruned 从几何×模式×宽度的候选槽上限扣除合法物理计划，含重复负载合并、未填满的搜索宽度和非法组合。peak_bytes 为候选构造与排序的 Python 跟踪峰值，不含仿真器或子进程。simulation_ns 是逐点 Host 耗时之和，非并行墙钟。

| hq | banks | candidate_count | pruned | eval_count | full_simulation_calls | peak_bytes | selected | oracle | gap |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 2 | 24 | 336 | 24 | 24 | 31640 | 5106 | 5104 | 0.0003918 |
| 4 | 4 | 54 | 306 | 54 | 54 | 68776 | 4244 | 4244 | 0 |
| 4 | 8 | 108 | 252 | 108 | 108 | 136988 | 4225 | 4225 | 0 |
| 8 | 2 | 32 | 328 | 32 | 32 | 41060 | 7984 | 7984 | 0 |
| 8 | 4 | 72 | 288 | 72 | 72 | 90084 | 6588 | 6583 | 0.0007595 |
| 8 | 8 | 144 | 216 | 144 | 144 | 184532 | 6408 | 6408 | 0 |
| 16 | 2 | 32 | 328 | 32 | 32 | 41060 | 15924 | 15924 | 0 |
| 16 | 4 | 72 | 288 | 72 | 72 | 88964 | 12825 | 12825 | 0 |
| 16 | 8 | 144 | 216 | 144 | 144 | 184532 | 12512 | 12512 | 0 |

[oracle_comparison](raw/oracle_comparison.csv) · [oracle_candidates](raw/oracle_candidates.csv)

![Fig. 20](figures/fig20_oracle.png)

[图 20 数据](figures/fig20_oracle.csv) · [SVG](figures/fig20_oracle.svg)

## 29. 算法运行开销

下表为 12 个场景中位数，时间均为 Host ns。placement_ns 是含物理页分配的候选生成，table_ns 是每候选热缓存特征汇总及查表均值。search_ns 含完整生成、全部候选评估和排序。decision_ns 仅为单次调度规则，未包含接口装载、页表验证或重算。固定规则未采样峰值内存。M6 的 L=96 离线训练单列，有 72 行。所有时间随运行环境变化。

| method | candidate_count | prune_ratio | placement_ns | table_ns | ranking_ns | search_ns | peak_bytes | decision_ns |
|---|---|---|---|---|---|---|---|---|
| Greedy | 48 | 0.6 | 10191102.50 | 100849.50 | 62582 | 15895323 | 111756 | 341 |
| M0 | 1 | 0 | 276174.50 | 0 | 0 | 276174.50 | — | 345 |
| M1 | 1 | 0 | 567840.50 | 0 | 0 | 567840.50 | — | 246.5 |
| M2 | 1 | 0 | 641486 | 0 | 0 | 641486 | — | 235 |
| M3 | 1 | 0 | 587207 | 0 | 0 | 587207 | — | 228 |
| M4 | 144 | 0.6 | 25848840 | 100420.50 | 144503 | 41926702.50 | 444472 | 228.5 |
| M5 | 144 | 0.6 | 25848840 | 100420.50 | 152342 | 41937117.50 | 444472 | 222 |
| M6 | 1 | 0 | 589202 | 0 | 0 | 589202 | — | 234.5 |
| Proposed | 144 | 0.6 | 25848840 | 100420.50 | 166523.50 | 41952793 | 444472 | 263.5 |

Proposed 的搜索中位数 41.95 ms，简单调度分支仅 263.5 ns。部署接口重查驻留计划的中位数 105.60 μs。候选宽度与开销同步报告，Greedy 评估预算更小，A0–A7 共用同一候选池。每种方法请求一次联合验证，重复的计划 ID 复用确定性结果，每个唯一点另跑本地对照。训练、成本建表、Oracle 和重放另计。Host 时间不计入 PU 周期。

主表联合计划实际描述符 372 至 9520 B。Host 端载入 supply.csv 和 model.json，序列化文件共 67784 B，磁盘字节不等于 Python 常驻内存。

[algorithm_overhead](raw/algorithm_overhead.csv) · [candidate_search_statistics](raw/candidate_search_statistics.csv) · [cost_storage](raw/cost_storage.csv) · [deployment_replay](raw/deployment_replay.csv)

![Fig. 22](figures/fig22_overhead.png)

[图 22 数据](figures/fig22_overhead.csv) · [SVG](figures/fig22_overhead.svg)

## 30. 硬件资源与面积敏感性

每个硬件点按物理上限计费。hw_storage_B 为 PCH 内逻辑存储总和，包含映射表保留和迁移缓冲，KV 阵列另列。ledger 将权重和部分输出映射到对应缓冲，避免重复记账。双路径按 R3 接收和控制预算加 E Gather、附加端口和控制单元计费。网络为总线位宽合计。Host 搜索不增加 Bank 计算单元。

| layout | design | dual_layout | cycles | hw_storage_B | bank_rx_B | bank_tx_B | pch_fifo_B | pch_contexts_B | output_B | network_bits | control_units |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D | R0 | True | 30537 | 558240 | 16640 | 16640 | 2080 | 2080 | 1024 | 1152 | 63 |
| D | R3 | True | 27446 | 558240 | 16640 | 16640 | 2080 | 2080 | 1024 | 1152 | 63 |
| E | R0 | True | 32717 | 558240 | 16640 | 16640 | 2080 | 2080 | 1024 | 1152 | 63 |
| E | R3 | True | 29559 | 558240 | 16640 | 16640 | 2080 | 2080 | 1024 | 1152 | 63 |
| D | R0 | False | 30537 | 474016 | 0 | 16640 | 2080 | 2080 | 1024 | 1152 | 27 |
| E | R0 | False | 32717 | 473632 | 0 | 16640 | 2080 | 2080 | 1024 | 1152 | 27 |
| D | R3 | False | 27446 | 492704 | 16640 | 16640 | 2080 | 2080 | 1024 | 1152 | 43 |

01 至 04 的物理储量和逻辑计数沿用原口径。沿用 04 的端口、连线、FMA、控制及算术相对权重，每字节代价取 10⁻⁵、10⁻⁴、10⁻³。双路径方案在这三档联合硬件的离散点中均被支配。T4 与 T8 的中档代理为 63.33/75.03，两者均在各自比较集的前沿。没有工艺库，未换算真实面积、能耗、温度或容量损失。

| layout | design | dual_layout | proxy0 | proxy1 | proxy2 | cycles |
|---|---|---|---|---|---|---|
| D | R0 | True | 36.16 | 86.4 | 588.8 | 30537 |
| D | R3 | True | 36.16 | 86.4 | 588.8 | 27446 |
| E | R0 | True | 36.16 | 86.4 | 588.8 | 32717 |
| E | R3 | True | 36.16 | 86.4 | 588.8 | 29559 |
| D | R0 | False | 32.37 | 75.03 | 501.6 | 30537 |
| E | R0 | False | 32.37 | 74.99 | 501.3 | 32717 |
| D | R3 | False | 34.59 | 78.93 | 522.4 | 27446 |

[hardware_resource_count](raw/hardware_resource_count.csv) · [area_sensitivity](raw/area_sensitivity.csv) · [pareto](raw/pareto.csv)

![Fig. 23](figures/fig23_pareto.png)

[图 23 数据](figures/fig23_pareto.csv) · [SVG](figures/fig23_pareto.svg)

## 31. 失败案例和算法不足

最明显的误判是 GQA-8、L=128。S²R 用 4 Bank/1 BG 把峰均 MAC 比从 2 降至 1，但跨层状态物理量从 68608 B 翻倍，尾部从 1752 增至 5998 周期，最终比 M6 多用 14.84%。等待指标可跨 Bank、Head 重叠，不能直接相加解释差值。几何负载均衡没有捕捉状态集中到达。L=512 也出现同方向失误。

共享和供数的联合建模能够识别重扫，规则策略也能利用这一点。增加搜索宽度未改变主表计划。归约表的离散到达模板、单组近似和同负载合并会遗漏相关到达与不同地址次序。表外预算需要重新校准。微基准不可直接推断真实 PIM 内部性能。连续追加只有短窗口，数值检查基于地址重建和事件归约，未进行 RTL 逐位写回验证。未建模真实流式服务、跨 PCH/Die、TSV、功率及热约束。无可信参数的 T16、全系统 Trace 和等面积搜索未执行。



## 32. 最终映射策略与十项决策

**默认采用校准静态表 M6。** 下表适用于 32 查询头、d=128、L=128/512、单流、S0 每口 16 B/周期、16 Bank、D、R0、T8-capable。它保留训练得到的原值，未用测试结果逐点重写。图 25 中间列为三种方法的事后最短观测，右侧为容量受限的搜索结果，均不充当部署训练数据。

| Hkv | G | n | bg | mode | shard | design | layout |
|---|---|---|---|---|---|---|---|
| 32 | 1 | 2 | 1 | 1 | cyclic | R0 | D |
| 16 | 2 | 4 | 4 | 2 | cyclic | R0 | D |
| 8 | 4 | 4 | 1 | 4 | cyclic | R0 | D |
| 4 | 8 | 2 | 2 | 8 | cyclic | R0 | D |
| 2 | 16 | 4 | 4 | 8 | cyclic | R0 | D |
| 1 | 32 | 4 | 4 | 8 | cyclic | R0 | D |

| 决策 | 部署建议 | 证据与边界 |
|---|---|---|
| 1 MHA | T1，每组 2 Bank 同 BG | M6 校准值。1 Bank 也接近最短，容量不足可扩展 |
| 2 GQA | G=2/4/8/16 分别 T2/4/8/8，分配见表 | G=8 的两 Bank 跨 BG 在两种长度领先 |
| 3 MQA | T8 分四批，4 Bank 跨四 BG | L=512 可离线复核 8 Bank，未自动重写表 |
| 4 并行度 | 按形状和容量选表，拓扑变化重新标定 | 只在新建页或显式迁移时改物理位置 |
| 5 T8 | 保留单 Context T8 候选 | 适合高 G，状态预算紧时可另选 T4 |
| 6 归约 | 主选 R0 | 上行窄且分片多时单独评估 R3，暂不部署双路径 |
| 7 布局 | 主选 D，热点多流独立评估 E | Prefill 固定，不做逐步转换 |
| 8 算法 | M6 查表，表外用 M3 并校验容量 | 联合搜索保留为离线分析与容量回退，未证明稳定增量 |
| 9 动态性 | 模型部署确定物理预算，Prefill 确定页表，请求释放时定队列，逐步追加 | 旧页固定，重排需显式复制 |
| 10 硬件 | 同一套 16 Lane PU、单块 A、2 路共享发射 Merge、BG Softmax、4 路 SRNU | 设计参数和依据见下表及 YAML |

| 部位 | 实施参数 | 依据 |
|---|---|---|
| PU 和批次 | 500 MHz，FP16 输入和权重，FP32 状态及输出，T1/2/4/8 | 00 数值、01 发射、05 复测，频率为假设 |
| Bank | 块 32，D 转置 16，1 个 4 KiB VTB，2 路 FMA，状态端口 32 B/周期 | 02/03，05 同预算布局 |
| BG | 4 Bank，2 路 EXP，4 槽 Gamma，128 bit 共享总线 | 03/04 模型 |
| PCH | 16 Bank，S0，R0，256 bit 状态链路，4 路 FMA，4 FIFO、4 上下文、2 输出槽 | 04/05，片内路径有待验证 |
| 控制 | Host 查表，PCH 128 KiB 描述符，16 B/周期，迁移缓冲 1 KiB | 05 参数化预算 |
| 并发 | 默认 1 流，多流独立预留标签和状态。错峰 rr，同批超槽分波，混合短优先，其他块交错 | 有限批次的候选规则，未证明全局最优 |

[候选配置](final_att_dram_candidate.yaml) · [decision_policy](raw/decision_policy.csv) · [architecture_selection](raw/architecture_selection.csv)

![Fig. 25](figures/fig25_policy.png)

[图 25 数据](figures/fig25_policy.csv) · [SVG](figures/fig25_policy.svg)

## 33. ATT-EXP-06 接口准备

已准备候选与接口。本批次只执行 05。示例从项目根目录运行，batch_dir 指向含本报告的目录。部署接口使用 M6，研究接口 att_dram.mapping.SelectMapping 对应 Proposed。两者复用 ExecuteMapping，结果含 metrics、requests、bank_load、resources、host_ns 和 validation。validation 标明结构检查与数值回归范围。新请求传 None，驻留请求传原计划，不能篡改历史页。

```python
from pathlib import Path
import yaml
from att_dram.mapping.deployment import AttentionWorkload, SelectMapping, ExecuteMapping

def replay(batch_dir):
    root = Path(batch_dir)
    cfg = yaml.safe_load((root / 'final_att_dram_candidate.yaml').read_text())
    hw = cfg['hardware']
    work = AttentionWorkload(32, 4, 128)
    plan = SelectMapping(work, {}, None, hw, root / 'cost_tables/supply.csv',
                         root / 'cost_tables/model.json')
    return ExecuteMapping(work, plan, hw)
```

复现命令为项目根目录下的 `.venv/bin/python -B -m att_dram.experiments.run_att_exp_05`。默认创建独立 UTC 批次。可用 `--measure` 和 `--publish 批次绝对路径` 两阶段运行。发布前校验测量输入、源码与输出。主表 id 绑定工作负载、物理计划和硬件，case_id 另含策略与实验轴。具体代码版本由清单的 SHA-256 确定。Host 计时随运行负载变化。发布后可用 `.venv/bin/python -B -m att_dram.mapping.audit 批次绝对路径` 独立复核。

[研究接口重放](raw/api_replay.csv) · [部署接口重放](raw/deployment_replay.csv) · [配置快照](config_snapshot.yaml) · [成本参数](cost_tables/model.json) · [实验索引](raw/axes.json) · [守恒与覆盖审计](conservation_audit.json) · [冻结审计](frozen_audit.json) · [清单](manifest.json)


