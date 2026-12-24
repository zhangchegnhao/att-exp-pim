"""Generate the Chinese report exclusively from this run and its resolved configuration."""
import json
import numpy as np
import pandas as pd


def report(s,d):
    def read(name):
        return pd.read_csv(d/'raw'/(name+'.csv'),low_memory=False)
    def fmt(x):
        if pd.isna(x):return '—'
        if isinstance(x,(float,np.floating)):
            if x==int(x):return str(int(x))
            return f'{x:.2f}' if abs(x)>=1000 else f'{x:.4g}'
        return str(x)
    def table(z,cols='',names=None):
        if cols:z=z[cols.split()]
        return '\n'.join(['| '+' | '.join(names or z.columns)+' |','|'+'---|'*len(z.columns)]+
            ['| '+' | '.join(map(fmt,row))+' |' for row in z.itertuples(index=False,name=None)])
    def gm(x):return np.exp(np.log(x).mean())
    def fig(i):
        p=next((d/'figures').glob(f'fig{i:02}_*.png')).relative_to(d)
        return f'![Fig. {i}]({p})\n\n[图 {i} 数据]({p.with_suffix(".csv")}) · [SVG]({p.with_suffix(".svg")})'
    def raw(*names):
        return ' · '.join(f'[{k}](raw/{k}.csv)' for k in names)
    parts=[]
    def add(title,body,*pics):
        parts.append('## '+str(len(parts)+1)+'. '+title+'\n\n'+body.strip()+'\n\n'+'\n\n'.join(fig(i) for i in pics))
    main=read('ssr_mapping_performance')
    comp=read('attention_type_comparison').sort_values(['length','G'])
    perf=read('performance')
    stats=read('main_summary')
    summary=stats.set_index('method').loc['Proposed']
    scale=read('scaling_efficiency').query('link==16')
    supply=read('supply_topology_validation')
    sat=read('saturation')
    model=json.loads((d/'cost_tables/model.json').read_text())
    reg=read('functional_regression')
    info=read('calibration')
    add('实验背景',f"""
在单 PCH 上为一层自回归 Attention 分配 KV 页、Head 批次和归约资源。查询向量已就绪，历史 KV 已驻留。目标是从任务释放到最后一个归一化结果离开 PCH 的周期数。系统级请求路由、Prefill 生成、Expert、MLA、GPU 传输和层间依赖均在边界外。

本批次有 {len(perf):,} 个去重后的静态联合事件点，每点还有独立的本地对照。另有 {len(read('decode'))} 组连续追加和 {len(read('iso_layout'))} 组同硬件布局配对。相同计划共用一次确定性测量。图表取自该批次的 CSV。全文周期为 500 MHz PU 周期，带宽单位为 B/周期，容量使用二进制 KiB。""")
    add('前期实验发现',f"""
00 的 FP64 参考及容差用于数值门禁。01 在 8 B/周期抽象供数下，Fixed、T4、S4 为 8238、2120、2952 周期，T4 与 S4 都只读 16 KiB。02 的 32 Token 对照中，D/E 的 QK 均为 1349，PV 为 1472/1359。03 的 A/D 同一任务为 50077/49680。04 的 4、8、16 Bank 本地结果为 50015、49648、50406，16 Bank 下 R0/R3 为 52478/51457。上述行均从历史配置重算并断言。00 仅有原始结果表，历史凭据以各自 manifest 为准。

{raw('calibration')}""")
    add('联合映射研究动机',"""
共享组越大，一次扫描可服务的查询越多。但受 RF 上限约束，超过 T8 仍会再次读取同一份 KV。把一组分散到更多 Bank 会产生更多局部状态，且同一条命令流上的列访问仍要排队。因而分别记录本地完成、最终输出、控制传输与 Host 决策耗时。基准是离线调过的 M6，同时报告每个工作负载中表现最好的已测方法。""")
    add('当前 Att-DRAM 硬件配置',"""
1 Rank、1 PCH、4 BG × 4 Bank，每 Bank 模型容量 16 MiB。16 路 FP16 乘、固定树、FP32 累加，每次读取 32 B 操作数，4 个交织点积位置/Head。A 架构单 Block Context，32 Token/块，Bank 2 路 FP32 FMA 与 QK/PV 共享发射。BG 共享 Softmax、2 路 EXP 与 Gamma 队列，128 bit 共享总线。R0 将局部状态传到 PCH 的 4 路 SRNU，4 个输入槽、4 个归约上下文、256 bit 链路，倒数乘向量，128 bit 输出。主试验 D、T8 上限、S0、单流。单独标明变更的实验才改变预算。

实际生效值按 05 硬件和每点计划覆盖历史默认值。PU 的 8 B/周期为 01 抽象配置，联合模拟的本地输入为 32 B/周期，返回口另行建模。见 [解析配置](resolved_config.json) 和 [最终候选](final_att_dram_candidate.yaml)。""")
    add('DRAM 供数拓扑重新验证',f"""
Bank 维护独立行缓冲、开关行期限、列访问和 PU 锁存器。每 BG 共享 Softmax 和状态路由。S0 共用一个返回口并保留 04 保守命令间隔。S1 每 BG 一个返回口，S2 每 Bank 一个。三者共用 Rank 命令流、16 个在途名额、ACT/PRE、tFAW=39 tCK 及刷新窗口。tCK=769 ps，tREFI/tRFC=5070/456。S1/S2 对同 BG 和跨 BG 的 tCCD、tRRD 分别用 4 和 2 tCK。S0-short 只改变长短间隔，仍共享返回口。命令是普通 RD/WR，未给内部 MAC 指令假定外部总线带宽。

每点流式读 4096 个 32 B 字。{len(supply)} 组合法组合经原 IDRAM 检查，并逐口检查重叠。下表固定 16 Bank、4 BG。aggregate 和 per_bank 分别为总带宽与均摊带宽，command_util 是命令占用比例。timing_stall 和 return_stall 按列命令期限计等待，不能直接相加还原总时间。回放只检查时序合法性。S1/S2 的片内布线、功率和真实控制器吞吐仍待实证。

{table(supply.query('banks==16'),'supply link ports aggregate per_bank command_util timing_stall return_stall')}

{raw('supply_topology_validation','trace_replay')} · [供数成本表](cost_tables/supply.csv)""")
    add('Bank 扩展瓶颈',f"""
单 KV 组，G=4，L=1024，紧凑放置，每口 16 B/周期。gain 为相对上一个 Bank 档位的时间降幅，efficiency 为相对单 Bank 加速比除以 Bank 数。local_only 禁用跨 Bank 传输并在局部状态就绪时释放，increment 包含反压改变本地执行时间的影响。tail 只量最后一个局部状态出现后至输出的时间。

{table(scale,'supply n bg local_only cycles gain efficiency consumed_bw increment tail')}

以最短测量时间的 105% 内最少 Bank 数定义本实验的 N_sat。下表列为每口带宽。单口长短时序对照有助于区分时序变化与返回通路分离的贡献。扩展结论局限于这组长度和 G。

{table(sat.pivot(index='supply',columns='link',values='N_sat').rename(columns=str).reset_index())}

{raw('scaling_efficiency','saturation','bank_scaling','timing_control')}""",1)
    add('MHA、GQA 与 MQA 工作负载特征',f"""
G=Hq/Hkv，Head h 读取第 ⌊h/G⌋ 组。单请求有效 MAC 为 2HqLd，FP16 历史容量为 4HkvLd B。下表是 Hq=32、d=128、L=128 完整层。logical_reads 含批次重读。单 KV 组扫描与完整层分别标记，单组 G=1 仅表示单头。

{table(main.query('length==128 and method=="Proposed"').sort_values('G'),'label hq hkv G mode useful_macs logical_kv allocated_B logical_reads read_bytes')}

{raw('workload_characterization','shape')}""",2)
    add('Head–Token 物理映射',"""
每个请求、KV 组有独立的有序 Bank 表，页由请求、KV 和全局块号唯一索引。Bank b 属于 BG ⌊b/4⌋，组内号 b mod 4。物理地址为 b×16 MiB 加页首偏移和页内偏移，行长 1024 B，列宽 32 B。每页 K 在前、V 在后，V 首址比 K 高 64d B。D 的 V 按 16 Token 转置，E 的 V 按 Token 连续。每个分片只生成一个局部状态/有效查询头。下图数字为页数，颜色按各面板独立归一化。

[全量计划及硬件](mapping_plans/all.json) · [逐页地址](raw/kv_placement.csv)""",3)
    add('Token Sharding',"""
长度为 L 的组有 K=⌈L/32⌉ 页。循环分片对页 k 取有序表第 k mod N 项，连续分片取第 ⌊kN/K⌋ 项。空 Bank 不生成状态。连续追加优先沿用末页所在 Bank，容量用尽才按原顺序扩展。新页调整只改变以后分配的完整页。覆盖位图仅用于验证，硬件用页号与标签。3 Bank、尾页、非整批及动态扩展均有测试。见 [分片表](raw/token_sharding.csv)。""")
    add('KV Cache 生命周期与容量',f"""
Prefill 决定初始位置。分配 128d B/页，尾页按整页计费。支持的 d 均使页长对齐整行，row_fragment_B 为零，padding_B 记录尾页空洞。每 Bank 先核验已用空间。每 PCH 保留 128 KiB 描述符和 1 KiB 迁移缓冲。页表 16 B/页、组 32 B/组、分配 1 B/Bank 项、调度 16 B/请求及 16 B/Bank。新请求不可别名已有页。代表性容量扫描为 Hq=8、Hkv=2、L=512。

{table(read('kv_capacity'),'capacity n bg allocated_B padding_B meta_B cycles')}

有 {len(read('capacity_rejections'))} 次候选或场景因预算拒绝，保留原因。动态序列计入新表项传输、K/V 追加、可见性、旁路、排空。迁移必须在旧状态释放后执行。{raw('capacity_rejections','bank_allocation')}""")
    add('Sharing-aware 成本模型',"""
每组逻辑读取 4Ld⌈G/R⌉ B，尾批效率 G/(R⌈G/R⌉)。理想匹配带宽 32/R B/周期。Sharing_Cost 按 G、R、d、有效 Token、16 Lane 和上下文上限调用 01 发射模型，统计 QK/PV 计算、RAW 和对齐传输。按真实页聚合到 Bank，计算项取最大 Bank 服务。端口等待、压回、Gather 和动态 VTB 的精确时间留给联合执行。见 [共享表](cost_tables/sharing.csv)。""")
    add('Supply-aware 成本模型',"""
对每个候选累加 Bank 流量。S1 另取最忙 BG，S0 另取整 PCH。用相应负载除以口宽，加入共享列命令间隔、E 的 Gather 端口及实测流式带宽项，取最大值。按拓扑和口宽匹配，以 10×Bank 数差加 BG 数差选择最近的流式样本。Softmax 用峰值 BG 的 MAC/(4d) 近似。estimate_lower_bound 是资源服务估计，含非理想计算项，不能用作严格数学下界。未将流式峰值直接当作实际 Attention 吞吐。""")
    add('Reduction-aware 成本模型',"""
离线调用 04 Reduction_Cost 的外部到达模式，按非空 Bank、BG、批次、维度、路径、链路和有限队列建表。到达差按计算负载量化到 0/64/256 周期，非整批分解为二次幂查表。每个 Head 有 N 个非空分片时需 N−1 次合并。d=128 时状态为 520 B，逐跳另计包头和拍填充。服务项取 PCH 拍数、平均 BG 拍数、SRNU 运算/4 和归一化服务/上下文数的最大值，尾部取最大表值。真实联合模拟保留到达次序和反压。见 [归约表](cost_tables/reduction.csv)。""")
    add('S²R-Mapping 算法',f"""
按可用 Bank、BG、分片和合法 T 枚举。逐组扩展有序轮转表，按 Bank 峰值、平方和、BG 峰值、平方和及容量压力排序，相同占用向量合并。贪心保留 1 条，有限搜索保留 3 条。给定硬件决定 D/E 与 R0/R3。搜索不允许切换已有物理布局。多组共享资源按全局负载重算。

令 C、B、S、U、F 分别为计算、供数、Softmax、归约服务和尾部。特征为 [max(C,B,S,U), min(C,B), S, U, max(0,C−B), F]。拟合相对残差，向初始系数施加 0.1 正则，系数下界 0.01。实得系数为 {', '.join(f'{v:.5g}' for v in model['coefficients'])}。预测前三名中距最低预测 8% 内优先少状态流量，再比读取量和预测时间。测试真值不参与该过程。""")
    add('算法伪代码及复杂度',"""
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

设几何组合数 J，组总数 K，轮转分支 V，宽度 W，物理 Bank 数 B，候选 P，页数 Q，查询头总数 H。含路径复制的分配时间上界 O(JK WV (B+K+log(WV)))，特征与排序在固定查表规模下约 O(P(Q+H+log P))。存储 O(P(Q+KB)+WV(K+B)) 加成本表。离线联合模拟另计。每个请求内首次申请 PCH 槽按 Head 顺序，提前到达的状态继续占上游槽，已经开启的 Head 允许按到达流式合并。""")
    add('强基线实现',"""
M0 使用 16 Bank 固定循环和最高 T4，各组同起点。M1 从可行的最小分片开始分散 KV 组。M2 用所有 Bank 分片。G 固定 4 Bank，HT 取 max(1,16/Hkv) 的整数部分。M3 按 MHA/GQA/MQA 分别选 1/4/16。M4 只用共享特征，M5 加供数。M6 在 L=96 的完整层上分 Hkv 用联合仿真选固定循环、紧凑或分散 BG 及可行 T4/T8，原样迁移到 L=128/512。Greedy 与 Proposed 共用全部成本特征。各方拥有相同 T8 能力，历史规则 M0 自限 T4。

[固定策略实测](raw/fixed_mapping.csv) · [M6 训练](raw/static_training.csv)""",4)
    oracle=read('oracle_comparison')
    add('小规模最优搜索',f"""
Hq=4/8/16，单组，L=65，可用 2/4/8 Bank。每个问题都枚举与该次 Proposed 相同的合法候选，包括可能存在空分片的较大 N。对轮转和宽度 3 规范化之后的 {oracle.candidate_count.sum()} 个候选逐一取真实联合时间的最小值。该参考只覆盖约定的候选集合。没有穷举任意地址排列或跨请求调度。离线开销见第 28 节。""")
    add('功能回归与模型校准',f"""
{len(info)} 项门禁与 {len(reg)} 条 FP64 对照均通过，最大绝对误差 {reg.max_abs.max():.4g}，最大相对 L2 {reg.relative_l2.max():.4g}。从页地址构造数据，沿 00 局部树和联合事件归约次序检查结果。覆盖 MHA/GQA/MQA、T1 至 T8、D/E、两种分片、R0/R3、3 Bank、短尾、双请求和追加。其余性能点逐项验证标识、覆盖、MAC、归约数、资源释放，无逐点 FP64 声明。

开发中曾遇到多个 KV 组抢占有限 PCH 槽后无法排空。修复后增加 Hq=32、Hkv=8、L=96、4 Bank 跨 4 BG、1/4 槽两组回归。另有三拓扑单信用压力测试。有限通过不提供任意到达下的无死锁或无饥饿证明。

{table(read('trace_replay'))}

{raw('functional_regression','calibration')} · [联合事件](traces/joint_S0.csv) · [DRAM 命令](traces/dram_S0.csv)""")
    full=main.pivot(index=['length','G'],columns='method',values='cycles').reset_index()
    add('主实验结果',f"""
同为 S0、16 B/周期、T8-capable、D、R0，固定 Hq=32 和 d=128。下表为完整层周期。每个 L、G 内的 MAC、物理预算、预分配 KV 字节和通信路径均相同。speedup=M6 时间/方法时间，按 12 点等权几何平均，超过 1 表示更快。with_descriptor 在启动前按 16 B/周期串行传输完整表。后续已驻留的请求只需变更部分控制信息。

{table(full)}

{table(stats,'method speedup wins ties losses worst best descriptor_speedup')}

S²R 相比 M6 为 {int(summary.wins)} 胜、{int(summary.ties)} 平、{int(summary.losses)} 负，几何平均 {summary.speedup:.4f}×，计入控制为 {summary.descriptor_speedup:.4f}×。Greedy 与 S²R 在这 12 点选择的物理计划 ID 全部相同。相对 M0 的提升主要见于能用 T8 的大共享组，M0 在短 MHA 和较小 G 反而领先。M6 已具备同一复用能力，额外搜索没有产生稳定收益。

{raw('ssr_mapping_performance','main_summary','mapping_baseline_comparison')}""",5)
    top=read('topology_main').pivot(index=['supply','G'],columns='method',values='cycles').reset_index()
    add('MHA、GQA 与 MQA 差异化映射',f"""
下表 selected_n 和 selected_bg 是每 KV 组的分配上限。best 为九个方法中实测最短者，同周期仅列一个。regret 使用该组最快周期作分母。MHA 有足够独立组，L=512 时单 Bank/组的 802299 周期略优于 M6 两 Bank 的 802574。L=128 时对应为 200826 与 200750，M0 为 197910。仅凭 MHA 类型无法唯一确定 N。

{table(comp,'length attention selected_n selected_bg mode cycles M6 speedup best best_n best_bg best_cycles regret')}

GQA-8 在两个长度均偏好 M6 的两 Bank 跨两 BG。MQA 的 L=128 只有 4 个有效块，分配 16 Bank 也只有 4 个非空分片。L=512 时 8 Bank 的本地时间 99807 比 M6 的 112571 少 12764 周期，增量归约从 4703 升至 10665，净省 6802。继续扩到 16 Bank，归约增量升至 17530，总时间变为 118205。GQA-16、L=512 的 M3 也略快于联合搜索。

同一硬件内再比较 S1/S2、L=128。两种拓扑下 GQA-8 仍然是 M6 领先。S1 的 MHA 可略受益，S2 则相反。独立返回口的数量和物理成本不能归入算法加速。

{table(top)}

真实模型形状取自项目 configs/qwen3_30b_a3b.yaml，Qwen3-30B-A3B 为 32/4/128。全部 Token 与到达序列均为合成。MHA 和 MQA 使用显式合成形状。未引入缺少本地配置的模型或真实推理 Trace。扩展形状覆盖 Hq=8/16/32/64 与 d=64/128/256 的 MHA、GQA-4 和 MQA，见 {raw('shape','representative_models','topology_main')}。""",13,24)
    add('Bank 与 BG 分配分析',f"""
在 16 B/周期、G=4、L=1024，S0 从 4 到 8 Bank 的本地收益仅 367 周期，归约增量多出 370，最终多用 3 周期。S0-short 在该档完全相同。S1、S2 的 8 Bank 最快，分别为 49269、48619，仍只比各自 4 Bank 快约 2.2%、1.0%。微基准的流式吞吐和真实依赖下的消费带宽有差别。图 6 和图 7 展示模型选择，图 10 为扫参实测最短值，两者须分开读。

{table(read('supply_choices'),'supply link n bg mode cycles consumed_bw increment')}

G=8、L=256 时各档最快均为 T8，最短时间对应的 Bank 数随链路与分离条件变化。长序列单组 G=4 在 L=131072 时，选择 8 Bank 为 6338933 周期，M0 为 6417191。所有 16 个长度均执行完整事件，无比例外推。短序列分配更多 Bank 可能只增加空索引。

{raw('sequence_length_sensitivity','bg_allocation','supply_resource_utilization','supply_choices')}""",6,8,10,12)
    ctx=read('context_capacity_sensitivity').query('G==8')
    led=read('hardware_resource_count')
    physical=led[led.id.isin(ctx.query('mode==max_heads').id)].sort_values('physical_contexts')
    iso=read('iso_running').copy()
    iso['req_per_Mcycle']=iso.throughput*1e6
    add('T4 与 T8 选择分析',f"""
单组 G=8、4 Bank、128 Token。T8 硬件运行 T4 仍需完整 T8 容量。改用 T8 后读取和扫描次数减半，最终时间从 13355 降至 8537，状态物理总量保持 34304 B。归约可能因到达更集中而改变排队。

{table(ctx,'max_heads mode cycles read_bytes raw_stall batch_eff pcontext_wait tail hw_storage_B')}

每 Bank 的字节和独立点积槽数如下。Query RF 按 01 双缓冲，运行状态、块输出和每头权重按实际预留计。

{table(physical,'physical_contexts query_rf weight_rf scores scalars outputs running dots accum context_tags physical_bank')}

每 Bank 固定 16640 B Running State 可放 8 条 T4 流或 4 条 T8 流。下表请求数不同，比较吞吐和可并发数。RF 与其他资源仍不同，不能称等总面积。T4-only 在多请求容量优先时有保留价值。

{table(iso,'max_heads batch cycles mean_latency req_per_Mcycle hw_storage_B')}

非二次幂下 G=5、6 的 T4 尾批效率为 62.5%、75%，L=256 均读 262144 B，周期分别为 25256、25489。形状选择和实际端口消耗见 {raw('sharing_ratio_sensitivity','temporal_mode_selection','context_capacity_sensitivity','iso_running')}。""",7,9,14)
    streams=read('multistream_mapping')
    st=streams.query('batch==32 and scenario=="mixed"').copy()
    st['req_per_Mcycle']=st.throughput*1e6
    mig=read('migration_cost')
    add('多流与动态 Decode',f"""
批量 1/2/4/8/16/32，独立页表、到达时刻和状态。均匀为 65 Token，混合循环 33/65/97，错峰间隔 700 周期。hot 集中起点，uneven 限制部分 Bank 剩余容量。另测 2/4 KV 组。请求延迟从释放到全部头输出，等待至首个 QK，吞吐为批量除以从零到最后完成时间。Jain 指数以各请求延迟倒数计算，slowdown 相对于同长度单独执行。样本不足以估计服务 P99。

同一到达批内，FIFO 按请求，rr 按 Head 批次轮转，interleaved 按块，balanced 优先短请求，supply 按 BG 轮转起点，pressure 以 PCH 槽数分波。调度为有限批次预排，后到请求不能提前发射。独立 KV 组只有一个 Head 批次且每 Bank 仅一页时，多种顺序可相同。32 流混合负载如下。

{table(st,'method cycles req_per_Mcycle mean_latency max_wait fairness max_residency')}

短请求优先降低了平均延迟和最大等待，Jain 同时下降。32 流 interleaved 的均匀与热点负载公平性分别为 0.833 与 0.360。没有外部 SLO，故按吞吐、平均延迟、公平性给出非支配集合。32 流硬件预留 2664352 B，未将多流状态摊回单流预算。

补测 8 条请求、129/161/193 Token、集中到同一 BG 的两个 Bank、G=8 分两批 T4。每 Bank 有多个块，轮转可改变服务顺序。rr 总时间最短，短请求优先的平均延迟最低，逐块交错的公平性最高。在单 BG 内供数轮转与逐块交错相同。该补测单列，不进入成本拟合或主表。见 {raw('schedule_contention')}。

{table(read('schedule_contention'),'schedule cycles mean_latency max_wait fairness')}

迁移试验从 95 Token、单 Bank、G=8 开始，连续 4 步，逐步写入、可见、联合归约、释放，最后排空。schedule 固定旧页并将 T4 提到 T8，其余均为 T4。new 仅改变后续整页。partial 和 full 仅复制需要换 Bank 的页，先预留目标空间，经 1 KiB 缓冲先读后写，阻塞计算直到页表更新。moved 是单方向字节，读写合计为两倍。未改变布局，转换成本为零。表内 total 包含复制及最终排空。

{table(mig,'action total attention append drain moved migration observed_delta break_even_estimate')}

full 在第一步已含 6596 周期迁移，共 17733 周期，低于静态的 20873。按四步平均节省估算也在一步回本。这里起点是单 Bank 热点，不能外推到已经均衡的历史页。默认不做逐步重映射。

{raw('stream_pareto','request_slowdown','stream_groups','decode_steps','migration_cost','migration_ports')}""",15,16,18)
    lay=read('iso_layout')
    add('D/E 布局交互',f"""
同一套双路径硬件始终预留 D 的 4 KiB VTB、E 的 4 KiB Gather 和两套控制，4 流预算合计 {lay.hw_storage_B.iloc[0]} B。固定 G=4，静态 L=129，动态从 L=95 连续四步，集中映射。下表给出循环和连续部署的最终周期。

{table(lay.pivot(index=['kind','shard','batch','n'],columns='layout',values='total').reset_index())}

循环 4 Bank 下，单流追加 D 更快，四流追加 E 更快。另一组 L=31 起步的 4 Bank 四流压力试验中，D 从 1 槽扩到 4 槽，溢出从 45056 B 降至零，耗时 64598 降至 56932。E 在 2/4/8 KiB 下为 53630/52961/54692。更大的缓冲会改变发射批次和时序。图 17 为各自单路径预算的容量扫描，不能视为严格等面积。未验证 D/E 原位转换。

{raw('iso_layout','iso_layout_steps','layout_mapping_comparison','decode')}""",17)
    add('归约架构选择',f"""
G=8、L=512、T8，紧凑放置。R3 用 BG 内 Bank FMA 二叉树，PCH 折叠各 BG 结果。4 Bank 时 R3 少传状态却多耗 337 周期，出现 144 个累计发射等待周期。16 Bank 时 R3 从 30537 降至 27446，状态流量从 137216 B 降至 84992 B。PCH 收窄至 64 bit 时，R0/R3 为 35715/28610。R0 的 FIFO 只留一个槽会升到 40966。

{table(read('reduction_sensitivity').query('mode==8 and bg==(n+3)//4'),'n bg design cycles increment tail state_physical issue_stall')}

增加 R3 单路径预算需 18688 B。对少分片主部署保留 R0。大分片且受限上行可独立评估 R3。双归约加双布局的联合实现没有提供稳定的单位资源收益。

{raw('reduction_resources','reduction_cost','joint_hardware')}""",11)
    ab=read('ablation_summary')
    add('消融实验',f"""
A0 不用三项，A1/A2/A3 分别只用共享、供数、归约，A4/A5/A6 为共享加供数、共享加归约、供数加归约，A7 全开。均保留硬件与联合验证约束，候选池和评估次数一致。关闭共享时用峰值 MAC/16 并移除扫描倍数对供数估计的影响。speedup 相对 A0，字节为 12 点累计值。

{table(ab,'method speedup wins ties losses read_B state_B mean_n peak_mean')}

A0 与 A1 均选 T1。在此打分和稳定排序下，只看计算或只看单次供数都没有抑制重读。A4 使累计读取量减少 {1-ab.iloc[4].read_B/ab.iloc[0].read_B:.1%}。A7 相对 A4 的额外几何平均加速为 {ab.iloc[7].speedup/ab.iloc[4].speedup:.4f}×，状态流量少 {1-ab.iloc[7].state_B/ab.iloc[4].state_B:.1%}。全开还启用近似平局保护，这个小增量无法单独归因于归约表。A0 的时间受 T1 平局顺序影响，不能将对 A0 的优势当作对强基线的优势。""",19)
    pred=read('prediction_summary')
    test=pred.set_index('split').loc['test']
    add('成本模型准确性',f"""
校准 L=64/96，G=1/4/8，宽度 16。验证 L=160，加入 G=2。独立测试 L=225，宽度降为 8，G=1/2/4/8。均为 8 查询头，覆盖三个供数模型。按长度分离，测试未用于拟合或静态调优。评估范围为固定循环候选子集，和 32 头主实验不同。每行 MAE/RMSE 以周期计，MAPE 和 P95 为绝对相对误差比例。按同一长度、G 和拓扑分组，取组内秩相关均值，top3 为前三名中含实际最短者的组比例。

{table(pred)}

测试 MAPE 为 {test.MAPE:.2%}，Top-3 命中率仅 {test.top3:.2%}。近似平局保护把平均选型损失从 {test.first_regret:.2%} 降至 {test.regret:.2%}，最坏仍有 {test.worst:.2%}。候选间周期接近时，低损失与较差排序可以并存。不能据此宣称模型可精确预测长序列或未知配置。

{raw('data_split','cost_model_accuracy','ranking','prediction_summary')}""",21)
    add('Oracle Gap',f"""
Gap=(选中周期−候选最短周期)/候选最短周期。{len(oracle)} 个问题中 {(oracle.gap==0).sum()} 个命中最短值，平均 {oracle.gap.mean():.4%}，最大 {oracle.gap.max():.4%}。这里只测短序列单组。pruned 从几何×模式×宽度的候选槽上限扣除合法物理计划，含重复负载合并、未填满的搜索宽度和非法组合。peak_bytes 为候选构造与排序的 Python 跟踪峰值，不含仿真器或子进程。simulation_ns 是逐点 Host 耗时之和，非并行墙钟。

{table(oracle,'hq banks candidate_count pruned eval_count full_simulation_calls peak_bytes selected oracle gap')}

{raw('oracle_comparison','oracle_candidates')}""",20)
    times=read('algorithm_overhead').query('axis=="main"')
    agg=times.groupby('method')[['candidate_count','prune_ratio','placement_ns','table_ns','ranking_ns','search_ns','peak_bytes','decision_ns']].median().reset_index()
    prop=agg.set_index('method').loc['Proposed']
    deploy=read('deployment_replay')
    add('算法运行开销',f"""
下表为 12 个场景中位数，时间均为 Host ns。placement_ns 是含物理页分配的候选生成，table_ns 是每候选热缓存特征汇总及查表均值。search_ns 含完整生成、全部候选评估和排序。decision_ns 仅为单次调度规则，未包含接口装载、页表验证或重算。固定规则未采样峰值内存。M6 的 L=96 离线训练单列，有 {len(read('static_training'))} 行。所有时间随运行环境变化。

{table(agg)}

Proposed 的搜索中位数 {prop.search_ns/1e6:.2f} ms，简单调度分支仅 {prop.decision_ns:.1f} ns。部署接口重查驻留计划的中位数 {deploy.resident_ns.median()/1000:.2f} μs。候选宽度与开销同步报告，Greedy 评估预算更小，A0–A7 共用同一候选池。每种方法请求一次联合验证，重复的计划 ID 复用确定性结果，每个唯一点另跑本地对照。训练、成本建表、Oracle 和重放另计。Host 时间不计入 PU 周期。

主表联合计划实际描述符 {main.query('method=="Proposed"').meta_B.min()} 至 {main.query('method=="Proposed"').meta_B.max()} B。Host 端载入 supply.csv 和 model.json，序列化文件共 {read('cost_storage').iloc[:2].disk_bytes.sum()} B，磁盘字节不等于 Python 常驻内存。

{raw('algorithm_overhead','candidate_search_statistics','cost_storage','deployment_replay')}""",22)
    hw=read('joint_hardware').merge(led[['id','proxy0','proxy2','bank_rx_B','bank_tx_B','pch_fifo_B','pch_contexts_B','output_B','network_bits','control_units']],on='id')
    add('硬件资源与面积敏感性',f"""
每个硬件点按物理上限计费。hw_storage_B 为 PCH 内逻辑存储总和，包含映射表保留和迁移缓冲，KV 阵列另列。ledger 将权重和部分输出映射到对应缓冲，避免重复记账。双路径按 R3 接收和控制预算加 E Gather、附加端口和控制单元计费。网络为总线位宽合计。Host 搜索不增加 Bank 计算单元。

{table(hw,'layout design dual_layout cycles hw_storage_B bank_rx_B bank_tx_B pch_fifo_B pch_contexts_B output_B network_bits control_units')}

01 至 04 的物理储量和逻辑计数沿用原口径。沿用 04 的端口、连线、FMA、控制及算术相对权重，每字节代价取 10⁻⁵、10⁻⁴、10⁻³。双路径方案在这三档联合硬件的离散点中均被支配。T4 与 T8 的中档代理为 63.33/75.03，两者均在各自比较集的前沿。没有工艺库，未换算真实面积、能耗、温度或容量损失。

{table(hw,'layout design dual_layout proxy0 proxy1 proxy2 cycles')}

{raw('hardware_resource_count','area_sensitivity','pareto')}""",23)
    add('失败案例和算法不足',f"""
最明显的误判是 GQA-8、L=128。S²R 用 4 Bank/1 BG 把峰均 MAC 比从 2 降至 1，但跨层状态物理量从 68608 B 翻倍，尾部从 1752 增至 5998 周期，最终比 M6 多用 14.84%。等待指标可跨 Bank、Head 重叠，不能直接相加解释差值。几何负载均衡没有捕捉状态集中到达。L=512 也出现同方向失误。

共享和供数的联合建模能够识别重扫，规则策略也能利用这一点。增加搜索宽度未改变主表计划。归约表的离散到达模板、单组近似和同负载合并会遗漏相关到达与不同地址次序。表外预算需要重新校准。微基准不可直接推断真实 PIM 内部性能。连续追加只有短窗口，数值检查基于地址重建和事件归约，未进行 RTL 逐位写回验证。未建模真实流式服务、跨 PCH/Die、TSV、功率及热约束。无可信参数的 T16、全系统 Trace 和等面积搜索未执行。""")
    static=pd.DataFrame([dict(Hkv=int(k),G=32//int(k),**v) for k,v in model['static'].items()]).sort_values('G')
    add('最终映射策略与十项决策',f"""
**默认采用校准静态表 M6。** 下表适用于 32 查询头、d=128、L=128/512、单流、S0 每口 16 B/周期、16 Bank、D、R0、T8-capable。它保留训练得到的原值，未用测试结果逐点重写。图 25 中间列为三种方法的事后最短观测，右侧为容量受限的搜索结果，均不充当部署训练数据。

{table(static,'Hkv G n bg mode shard design layout')}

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

[候选配置](final_att_dram_candidate.yaml) · {raw('decision_policy','architecture_selection')}""",25)
    add('ATT-EXP-06 接口准备',"""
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

[研究接口重放](raw/api_replay.csv) · [部署接口重放](raw/deployment_replay.csv) · [配置快照](config_snapshot.yaml) · [成本参数](cost_tables/model.json) · [实验索引](raw/axes.json) · [守恒与覆盖审计](conservation_audit.json) · [冻结审计](frozen_audit.json) · [清单](manifest.json)""")
    assert len(parts)==33
    assert main.query('method=="Greedy"').id.tolist()==main.query('method=="Proposed"').id.tolist()
    header=f"""# ATT-EXP-05　共享、供数与归约感知的 Head–Token 映射

批次 `{d.name}`　·　单 PCH 事件模拟　·　候选硬件评估

**建议采用校准静态表 M6。** 12 个完整层对照中，联合搜索相对 M6 的几何平均加速比为 {summary.speedup:.4f}×。最佳收益出现在 512 Token 的 MQA，最大损失出现在 128 Token 的 GQA-8。优先保留高共享比例下的 T8 复用能力，并将复杂搜索留作离线分析。

"""
    (d/'ATT-EXP-05_report.md').write_text(header+'\n\n'.join(parts)+'\n')
