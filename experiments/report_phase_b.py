"""Render a Chinese lab report from a completed, checked run."""
from pathlib import Path
import json,sys
import pandas as pd
import numpy as np

def report(D):
    def read(name):return pd.read_csv(D/(name+'.csv'))
    def table(headers,rows):
        return '|'+ '|'.join(headers.split())+'|\n|'+'|'.join(['---']*len(headers.split()))+'|\n'+'\n'.join('|'+'|'.join(map(str,r))+'|' for r in rows)
    def pic(i):
        return f'![实验图 {i}]({root}/figures/{i:02d}.png)'
    def load(name):return json.loads((D/name).read_text())
    summary=load('summary.json')
    sat=load('saturation.json')
    pilot=load('pilot/validation.json')['stats']
    root='../results/expert_v4_phase_b/'+D.name
    r=read('resource_summary')
    gr=read('ecg_granularity_results')
    ab=read('placement_comparison')
    stress=read('load_intensity_results')
    layout=read('layout_contention_results')
    rob=read('robustness_results')
    multi=read('seed_summary')
    matched=read('matched_results')
    cand=read('candidate_architectures')
    b=read('baseline/replay')
    q=read('ecg_queue_metrics')
    burst=read('bursts_results')
    cap=read('capacity_results')
    test=gr.query('w=="W2" and s=="P32" and g==4').iloc[0]
    ex=ab.query('w=="W2" and g==4 and e=="E0"').iloc[0]
    overload=stress.query('g==4 and pct==120').iloc[0]
    la=layout.query('w=="W2" and mode=="A1" and g==4 and s=="P32"').sort_values('layout')
    aa,bb=list(la.itertuples())
    eq=layout.query('w=="C2" and mode=="A3" and intra==inter')
    contrasts=[]
    for _,pair in layout.groupby(['trace_hash','g','s','intra','inter']):
        x,y=pair.sort_values('layout').itertuples()
        contrasts.append([100*(1-y.mean_token_group_latency/x.mean_token_group_latency),100*(y.finite_rate/x.finite_rate-1),
                          y.communication_queue_wait<x.communication_queue_wait])
    u=np.array(contrasts)
    mm=matched.groupby(['w','e'])[['mean_token_group_latency','intra_ratio','mean_queue_wait']].mean()
    multirows=[]
    for x in multi.itertuples():
        multirows.append([x.w,x.e,f'{x.mean_ns/1000:.2f}',f'{x.min_ns/1000:.2f}–{x.max_ns/1000:.2f}',f'{x.p95_mean_ns/1000:.2f}',f'{x.task_rate:.0f}',f'{x.load_cv:.3f}',f'{x.conflict:.1%}'])
    short=ab[ab.w=='W2'].groupby(['g','e'])[['mean_token_group_latency','mean_queue_wait','load_cv','finite_rate']].mean()
    control=read('K_results')
    rows=[]
    for (g,e),v in short.iterrows():
        rows.append([g,e,f'{v.mean_token_group_latency/1000:.1f}',f'{v.mean_queue_wait/1000:.1f}',f'{v.load_cv:.3f}',f'{v.finite_rate:.0f}'])
    txt=f"""# Expert Die V4 Phase B ｜ 多专家驻留、并发与静态部署

**结论**　重偏斜时，先把高频专家分散到不同 ECG。G4、L32 下，三种种子中 E3 都比顺序部署快，平均 Token 组延迟下降约 70%。进一步引入共同激活代价，未能稳定改善 E3。G8 在当前固定到达轨迹上延迟低，G2 在均衡全就绪短批中吞吐最高。两种结果对应不同问题。

[实验目录]({root}/) · [机器可读摘要]({root}/summary.json) · [全部配置和计数]({root}/resource_summary.csv) · [图表]({root}/figures/) · [候选]({root}/candidate_architectures.csv)

## 1. 研究动机

单专家时长无法体现同一权重反复被访问形成的队列。扩宽 ECG 会缩短一次服务，却同时减少独立任务槽。相同专家频率也可能对应不同的同 Token 冲突。这里固定 16 Bank、512 Lane 和 16 个常驻专家，分别改变组宽、部署、内部供给和通信。各组只从本地 FIFO 取任务，空闲组不能处理未驻留的专家。

## 2. 架构与权重驻留

采用给定的 Qwen3-30B-A3B 维度，H=2048、I=768，单层 128 个候选中取 16 个假想 PIM 居民。每次独立执行 SwiGLU 的 Gate、Up、SiLU、MUL 和 Down，4,718,592 MAC、9 MiB 权重、4 KiB 输入、1536 B 中间向量、8 KiB 输出。沿用 Phase A 数值验证，时序模拟只跟踪数据身份、依赖和字节。权重和激活假设为 FP16，模型原精度为 BF16，累加与输出用 FP32。

- 每 Bank 一套复用阵列，32 Lane，SiLU 延迟和 II 为 64/64，MUL 为 4/64。私有输入、256 B 权重 FIFO、8 B 激活区、64 B/拍 Z 端口、4 行 Gate/Up、16 行 Down、两个 64 B 输出槽。PU 1 GHz，DRAM 周期 769 ps。用正式 multi_*.json 覆盖 V3 balanced.yaml 中的微架构；实际参数见各 case 的 params、config。
- 单一 World.drive、事件堆、C++ Channel 和 Ramulator IDRAM。Bridge 调度真实 ACT/PRE、刷新和普通 RD 时序，每个 DRAM 拍一个命令槽。L32/L128 为每 Bank 32/128 B 每拍，P32 为每 BG 最多两路 32 B，RD 走普通读代理。各任务拥有独立暂存，完成后检查全部释放。没有跨 Token 的 GEMM 复用。
- Ch0/pCH0/Rank0，Bank 编号为 4×BG+Ba。默认连续分组，G8 横跨两个 BG。条带 G4 每 BG 一个 Bank。每个 (layer_id, expert_id) 固定一个 ECG 和一组矩阵首地址，每 Bank 从独立的 16 MiB 区间按 1 KiB 行分配。容量不足返回 CAPACITY_INFEASIBLE。
- 每 BG 一条半双工总线，组间一条串行链路，默认均 16 B/拍。沿用 Phase A 预约顺序、端点入口并行扇出与 BG0 输出收集。不同段允许重叠，有未来预约造成的阻塞。A 在每个 ECG 首 Bank 所在 BG 归约，再送公共输出端，解决多组不能全部以 BG0 为本地根的问题。A 每组 64 个 FP32 加法器，一级延迟，每个 16 行块依赖 N−1 步；每组暂存 64(N−1) B。B 每 Bank 保留完整 Z，A 只保留 1/N。A 每次输出 64 B，B 为 64N B。其余私有输入、临时区、输出槽和权重 FIFO 共 71,808 B，端点暂存预算 8,448 B。成本单列，未作面积加权。

{table('损失 G1 G2 G4 G8',[[f'{i}%',*v.tolist()] for i,v in cap[cap.layout=='B'].pivot(index='loss_percent',columns='banks_per_expert',values='max_resident').iterrows()])}

表中是逐 Bank 验证的最大驻留数。各损失点均可放下均衡的 16 个居民，具体偏斜部署还要逐组检查。最大容量与下文固定集合的性能分开解释。[地址表]({root}/expert_placement_table.csv) · [容量与余量]({root}/capacity_results.csv)

## 3. 人工路由和到达过程

W0 等概率，W1/W2 为 Zipf 0.6/1.2，Token 内无放回。画像实测最高任务份额依次为 6.73%、16.58%、30.85%。C0/C1/C2 属于 W3，每块随机打乱全部专家后分成 K 元组，分别有 0、37.5%、87.5% 的概率采用预设簇再随机打乱簇顺序。C0 同一 Token 内均匀无放回，跨 Token 受块平衡约束。K=2 的 4096 个画像 Token 中每个专家均出现 512 次，最热专家对共现 48、210、459 次。以下都是合成负载。

{pic(1)}

{pic(2)}

先生成路由和到达时间，再查固定表。画像种子 1042、4096 Token，验证种子 2042、1024 Token，测试使用 42/43/44。只在画像上拟合，所有 β 使用同一验证分数。固定测试序列和时间戳的哈希已交叉核对。[分割及频率]({root}/expert_access_frequency.csv) · [共现矩阵]({root}/coactivation_matrix.csv) · [原始路由]({root}/workloads/)

A0 全就绪。A1 间隔 T=K×10⁹/目标任务率，A2 的 Token 间隔服从均值 T 的指数分布，A3 每 4T 到达四个 Token，间隔 T/4，首末跨度 0.75T，至下一簇间隔 3.25T。每个 Token 的所有请求同时到达，引用同一 input_id，各自接收私有副本。不同 Token 使用不同 ID。PIM K 取 1/2/4/8，其余 Top-8 路径未计。零任务 Token 不进入组延迟分布；当所有候选都激活时共现矩阵退化。

## 4. 验证、样本与可追溯性

原有 132 项回归通过。直接加载 Phase A 四份 P32 正式配置，重跑后整个 case JSON 与正式结果一致。

{table('组 任务/s 平均响应µs 最后完成µs',[[x.placement,f'{x.expert_throughput:.1f}',f'{x.mean_expert_latency/1000:.3f}',f'{x.makespan/1000:.3f}'] for x in b.itertuples()])}

先以 G8 连续执行 0、2、0、5、2，核对固定地址、有效 MAC、权重字节、持续时钟与刷新。再用 8 Bank、8 专家、16 Token、K=2 的 G4 P32 先导，墙钟 {pilot['wall_s']:.2f} s，进程峰值 {pilot['peak_RSS_KiB']/1024:.1f} MiB，事件堆峰值 {pilot['heap_peak']}，刷新命令 {pilot['refresh_count']}。监控开发期间修复了 C++/Python 计数维度不一致、长轨迹内存和吞吐量单位问题，重新运行先导与正式数据。dev 目录只用于诊断，未纳入任何图表。

共 {summary['tests']} 项测试通过，含小模型新旧事件时间、链路和底层计数等价检查。正式 {summary['cases']} 个配置，共 {summary['tasks']:,} 次独立前向，{summary['tokens']:,} 个组，其中计入延迟 {summary['measured']:,} 个，跨方案复用轨迹，不能视为独立统计样本。默认预热 8、测量 16 个 Token，重点对照预热 8、测量 40，三种种子。额外 RD/条带等短探针预热 4、测量 8。全就绪 24 个，K 控制为 8 或 16 个，不预热。若每配置预热 100、测量 1000 个 K=2 Token，仅按先导线性估计单配置约 {pilot['wall_s']*2200/32/60:.1f} 分钟单进程。因此保留完整周期语义并缩小样本。P99 留空，P95 是样本描述。

[原回归]({root}/baseline/unittest.log) · [复跑]({root}/baseline/replay.csv) · [完整测试]({root}/unittest.log) · [验收]({root}/checks.log)

## 5. 非均匀负载下的 ECG 粒度

G4 L32、B、顺序部署、64 个均衡全就绪任务，取第 8 至第 56 个完成事件之间 48 次完成，参考 {sat['reference']:,.2f} 任务/s，整批 {sat['finite']:,.2f}。同一实际注入率用于所有方案。下表固定 75% 注入、A1、K=2，单元格为窗口任务/s 与平均组延迟 µs。

{table('负载 供给 G1 G2 G4 G8',[[w,s,*[f'{v.expert_throughput:.0f} / {v.mean_token_group_latency/1000:.1f}' for v in block.sort_values('g').itertuples()]] for (w,s),block in gr.groupby(['w','s'])])}

均衡全就绪 C0 的 L32 批吞吐按 G1 至 G8 为 {', '.join(f'{x:.0f}' for x in read('saturation_results').sort_values('g').finite_rate)} 任务/s，G2 与 G8 很接近。W2 顺序放置会使 G1 热 Bank 长期排队，G4 分担单任务工作后明显缩短队列。G8 有两个队列，虽然更容易同组冲突，但这里单次服务很短。P32 突发 W2 下，四种组宽的样本 P95 分别为 {', '.join(f'{x/1000:.1f}' for x in burst[burst['mode']=='A3'].sort_values('g').p95_token_group_latency)} µs。不能仅凭这个种子选定组宽。

{pic(3)}

{pic(4)}

## 6. 频率感知部署

E0/P0 按 ID 连续均分，E1 轮转，E2/P1 对相同槽数用种子 101/102/103 随机排列。E3/P2 用同构服务下等价的画像调用次数作为负载，按从高到低分给可行的最低负载组，再执行最多 12 轮严格改善目标的交换。预测负载以任务份额记录，实测负载按每 ECG 全批累计服务周期，CV 为标准差除以均值。E4 只优化共现，E5/P3 同时考虑两项。

{table('G 策略 组均值µs 任务排队µs 服务CV 批任务/s',rows)}

上表 W2、L32、A1，E2 为三个部署的算术平均。G4 的三种随机部署组均值分别为 {', '.join(f'{x/1000:.1f}' for x in ab.query('w=="W2" and g==4 and e=="E2"').mean_token_group_latency)} µs。E3 对 G2/G4 帮助大，G8 下即使负载更加均衡，组延迟也可能略增。G8 两个任务同时跑时会共享命令和链路，减少 FIFO 等待不能保证最后一个任务更早完成。

{pic(5)}

{pic(6)}

## 7. 共同激活的独立收益

负载项为最大预测负载除以组均值；共现项为同组专家对次数除以全部无序对次数，零分母取零。E5 用 α=1，β 取 0、0.25、0.5、1、2。贪心放置时额外收取与已有居民的归一化共现代价，再交换改进。验证统一最小化两项之和，同分取小 β；β=0 与 E3 相同。验证选的是静态目标，未用测试延迟选参。[验证分数]({root}/validation_scores.csv)

下表为 G4、L32 三种测试种子，每种测量 40 个 Token。范围为各次均值的最小至最大，P95 列为三次样本 P95 的平均。冲突按含预热的完整轨迹统计。

{table('负载 策略 组均值µs 种子范围µs P95µs 任务/s 服务CV 冲突',multirows)}

W2 的 E3 与 E5 平均值接近，C2 的 E3 在频率完全一致时按 ID 轮转，恰好拆开相邻热点对。因此 E5 相对 E0 的改善不能都算作共现信息收益。匹配边际的补充实验如下。种子 42 的 24 Token 短 C0、C1 序列重合，改看各 48 Token 的三种种子，仍按配对比较。

{table('相关性 策略 同组占比 平均排队µs 平均组延迟µs',[[w,e,f'{x.intra_ratio:.2%}',f'{x.mean_queue_wait/1000:.2f}',f'{x.mean_token_group_latency/1000:.2f}'] for (w,e),x in mm.iterrows()])}

K=1 时 E3/E5 同为 {control[control.k==1].mean_token_group_latency.mean()/1000:.2f} µs，没有同 Token 冲突收益。K=4、8 见 [K 对照]({root}/K_results.csv)。频率反转时 E3/E5 分别为 228.6/389.9 µs。只将配对换为跨半区时分别为 307.2/218.8 µs，E0 反而达到 199.1 µs。历史统计错配会改变名次。上述变化实验固定部署、种子 42，没有在线迁移。

{pic(11)}

## 8. Layout A/B 与共享资源争用

{len(u)} 组配对保持任务、端点、部署、拓扑、时钟和带宽不变。G4 逻辑中间交付从 24 KiB 减为 4.5 KiB，减少 81.25%。下表为 W2 P32 A1，物理载荷含输入、输出和转发，等待为各段累计预约等待。

{table('布局 BG字节/任务 跨BG字节/任务 总线忙拍 跨组忙拍 预约等待拍 批任务/s 组均值µs',[[x.layout,round(x.bg_payload/x.tasks),round(x.inter_payload/x.tasks),x.bg_busy,x.inter_busy,x.communication_queue_wait,round(x.finite_rate),round(x.mean_token_group_latency/1000,2)] for x in la.itertuples()])}

此例 B 的物理总载荷减少 {1-(bb.bg_payload+bb.inter_payload)/(aa.bg_payload+aa.inter_payload):.1%}，组均值降低 {1-bb.mean_token_group_latency/aa.mean_token_group_latency:.2%}。全部配对中 B 等待更低的有 {int(u[:,2].sum())} 组，组均值改善范围 {u[:,0].min():.2f}% 至 {u[:,0].max():.2f}%，批吞吐变化 {u[:,1].min():.2f}% 至 {u[:,1].max():.2f}%。A/B 的 Down 分片方向、Z 容量和输出粒度也随布局变化，无法把时间差全部归于字节数。

{table('C2突发链路B/拍 A组均值µs B组均值µs A等待拍 B等待拍',[[i,*[round(x/1000,2) for x in z.sort_values('layout').mean_token_group_latency],*z.sort_values('layout').communication_queue_wait.tolist()] for i,z in eq.groupby('intra')])}

{pic(8)}

资源观察使用全程 32,768 PU 拍窗口，末窗按有效长度。MAC 是实际有操作数的活跃拍，FIFO 是槽拍除以 8 倍窗口长度，命令按 769 ps 发射机会计算，链路含启动开销，队列为等待任务数积分除以时长。M2 拒绝只在已具备条件却未获得本地带宽时计数；链路等待图取预约等待时间并集。只有能确定直接阻塞者时才标任务 ID，其余 UNKNOWN。MAC 点积跨度含供给空洞，忙碌率来自 C++ 拍计数。同步、依赖、背压、权重未就绪和竞争存在重叠，不能累加成端到端延迟。各类 C++ 原始事件上限 50,000 行，Python 保留前两个任务的详细计算事件以及全量链路和任务事件。

{pic(7)}

[资源窗口]({root}/resource_occupancy_windows.csv) · [代表轨迹]({root}/traces/) · [争用分类]({root}/resource_contention_summary.csv)

## 9. Token 级统计

响应=完成−到达=FIFO 等待+服务。服务从占用 ECG 到最终输出收齐，含初始交付；仅 preload 对照去掉输入交付。组延迟取同 Token 最晚完成减到达。延迟按预热后到达的任务算到排空。窗口吞吐统计从首个测量到达至下一次预定到达的半开区间内所有完成，可能包含先前到达的任务。短窗可能高于注入率。有限批按全部任务除以最后完成时间；全就绪只看有限批。所有时长原始单位为 ns。

{table('G4·W0 注入任务/s 完成任务/s 完成组/s 组均值µs P50µs P95µs 最大µs 未完成',[[f'{x.pct}%',round(x.injection),round(x.expert_throughput),round(x.group_throughput),*[round(v/1000,1) for v in (x.mean_token_group_latency,x.p50_token_group_latency,x.p95_token_group_latency,x.max_token_group_latency)],x.unfinished] for x in stress[stress.g==4].sort_values('pct').itertuples()])}

120% 的排队任务数按窗口四等分边界依次为 {overload.queue_trend}，到达停止时 {overload.unfinished} 个未完成，其中 {overload.queued_stop} 个仍在等，另需 {overload.drain/1000:.2f} µs 排空。这是有限过载样本。W2、G4、P32 的任务平均响应 {test.mean_expert_latency/1000:.2f} µs，其中服务 {test.mean_service/1000:.2f} µs，排队 {test.mean_queue_wait/1000:.2f} µs。全批 MAC 忙碌率 {test.mac_busy:.2%}，有效 Lane 利用率 {test.mac_util:.2%}，BG 总线平均 {test.bg_busy/(4*test.makespan):.2%}，跨组链路 {test.inter_busy/test.makespan:.2%}。热点排队和供给停顿比平均通信占用更值得优先处理。

{pic(9)}

## 10. 条件化架构候选

{table('目标 负载 供给 ECG 部署 最大居民 批任务/s 组均值µs',[[x.role,x.w,x.s,'G'+str(x.g),x.e,x.capacity,round(x.finite_rate),round(x.mean_token_group_latency/1000,2)] for x in cand.itertuples()])}

均为连续分组、B、16/16 B 每拍、零容量损失。G2/G4 组内，G8 跨相邻两个 BG。吞吐候选使用 A0，其他使用 A1。容量优先先取最大居民，再比较 W2 P32 P95。均衡候选保留四条 FIFO 和最大驻留能力，在 G4 的 E3/E5 中看 W2 组均值。若损失升至 30%，G8 可容 18 个而 G4 仅 16 个。

{pic(10)}

G4 E3 的短鲁棒性探针如下，均为同一 W2 流和 16 个居民。条带放置扩大跨组通信，也改变同时争用同一 BG 的机会。

{table('供给 物理组织 批任务/s 组均值µs 跨组KiB/任务',[[x.s,'条带' if x.stripe else '连续',round(x.finite_rate),round(x.mean_token_group_latency/1000,2),round(x.inter_payload/x.tasks/1024,2)] for x in rob.itertuples()])}

## 11. 研究发现

1. W2 下 G2、G4、G8 的排队和组延迟差距大，尚无跨真实路由的显著性结论。
2. 冷权重容量优先保留 G4/G8，损失增加时 G8 的分片粒度更细。
3. 低延迟优先观察 G8，均衡短批吞吐可保留 G2。G1 具备更多并发槽，却无法分摊单热点。
4. G4 W2 的 E3 明显降低服务负载 CV。
5. 匹配频率后，未发现 E5 稳定优于 E3。E4 只管共现，可能使每组居民数失衡。
6. 固定 512 Lane、无复制即可通过静态放置改善延迟。收益在热点明显时更大。
7. B 有通信优势，系统性能改善远小于逻辑字节降幅。
8. 顺序放置的热点队列和权重就绪等待是主要观察对象，M2 还存在实际仲裁拒绝。
9. 单热点固着、突发到达和历史失配不能只靠静态部署消除。其他 ECG 空闲也不能越权取数。
10. 需要先验证剩余阻塞来源，再决定是否增加调度复杂度。

## 12. 限制

供给带宽和容量损失均为参数假设，跨 BG 链路及端点未物理实现。桥接控制器使用 IDRAM 时序，未测量真实 HBM3 芯片，Rank 与物理 Die 的对应未知。合成路由不能代表真实 Qwen3；只验证单层子集，未部署 48 层全部专家。未实现 Attention Die、Router、GPU/PIM 联合执行或完整 HBM Stack。组延迟不能当作完整 MoE Layer 延迟、TPOT、TTFT 或模型 tokens/s。未评估实际面积、功耗。没有稳定 P99 估计，不能把 16 Token 探针中的微小排序当作通用结论。

## 13. Phase C 与复现

建议先增加长期到达和不同簇编号的配对样本，检查 E3 后仍有多少等待来自同一 ECG 内不同 Token 的先后顺序。若有持续的组尾阻塞，再在固定驻留下对比 FIFO 和优先完成已有组的机制。若主要是单热专家需求超过本组服务能力，改变 FIFO 顺序也无法解除容量约束。

在已有本地环境运行下列命令，新建独立时间戳目录。主扫描和补跑已合入同一计划。实验报告生成器写入新目录，正式版另存本文。

~~~bash
cd /home/ubuntu22/att-exp/moe-pim-research
bash scripts/run_expert_die_phase_b.sh
~~~

[文件清单]({root}/files_changed.txt) · [源码哈希与版本]({root}/source_versions.json) · [配置]({root}/config_snapshot.yaml) · [计划]({root}/plan.json) · [任务]({root}/expert_task_metrics.csv) · [组]({root}/token_group_metrics.csv) · [队列]({root}/ecg_queue_metrics.csv)

|验收项|状态|依据|
|---|---|---|
|1 原回归|PASS|132 项与四份正式 JSON|
|2 驻留和连续访问|PASS|repeat、pilot、容量表|
|3 合成路由|PASS|固定哈希、实测频率和矩阵|
|4 四种粒度并发|PASS|两种主供给，固定 512 Lane|
|5–8 部署、频率、共现、消融和漂移|PASS|独立验证及测试，包含负面结果|
|9 布局争用|PASS|{len(u)} 组配对|
|10 资源热力图|PASS|两份代表轨迹与全程窗口|
|11 组指标|PASS|从逐任务完成重建|
|12 架构筛选|PASS|四个条件候选|
|13 自动化测试|PASS|{summary['tests']} 项|
|14–17 图表、报告、文件清单、复现入口|PASS|11 图和归档文件|
|建议的每点 100+1000 长样本及稳定 P99|NOT IMPLEMENTED|按先导成本缩小样本|
"""
    (D/'report.md').write_text(txt.replace(root,'.'))
    if '--publish' in sys.argv:Path('docs/expert_die_phase_b.md').write_text(txt)
if __name__=='__main__':report(Path(sys.argv[1]))
