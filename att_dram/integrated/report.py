"""Render the Chinese review from the batch's own CSVs."""
from .tables import pd,np,read

def write(d):
    def r(k):return pd.read_csv(d/'raw'/(k+'.csv'),low_memory=False,keep_default_na=False)
    def fmt(x):
        if isinstance(x,(float,np.floating)):return f'{x:,.7g}' if abs(x)<10 else f'{x:,.2f}'
        if isinstance(x,(int,np.integer)):return f'{x:,}'
        return str(x)
    def tbl(x,cols=None):
        if cols:x=x[cols.split()]
        row=lambda a:'| '+' | '.join(fmt(v) for v in a)+' |'
        return '\n'.join([row(x.columns),row(['---']*len(x.columns))]+[row(b) for b in x.itertuples(index=False,name=None)])
    def fig(i):
        p=next((d/'figures').glob(f'fig{i:02}_*.png')).stem
        return f'![图 {i}](figures/{p}.png)\n\n[矢量图](figures/{p}.svg) · [绘图数据](figures/{p}.csv)'
    def wide(z,x,y,k):
        out=z.pivot(index=x,columns=y,values=k)
        if y=='shape':out=out[['MHA','GQA-2','GQA-4','GQA-8','GQA-16','MQA']]
        return tbl(out.reset_index().fillna('—'))
    def gm(x):return np.exp(np.log(x).mean())
    m=r('overall_performance')
    f=r('all_static')
    cal=r('calibration')
    num=pd.concat([r('functional_regression'),r('selected_numeric')])
    pairs=r('pair_summary')
    hw=r('hardware_summary')
    q=m[m.G==8]
    selected=m[m.method=='B1']
    selected28=selected[selected.tag=='base']
    h4=m[(m.method=='B2')&(m.G>=8)]
    ab=m[(m.G==8)&(m.length==4096)]
    units=r('softmax_srnu_sensitivity')
    long=units[units.axis=='long_units']
    mp=r('mapping_generalization')
    unseen=mp[(mp.tag=='')&(mp.method=='Extended')]
    life=r('kv_lifecycle_statistics')
    scale=r('multistream_throughput')
    cap=r('dram_capacity_model')
    eng=r('energy_breakdown')
    sel=r('selected_replay')
    ctrl=r('control_overhead')
    act=r('bank_scaling')
    cfg=read(d/'start.json')
    limits="""# 适用范围与未完成验证

- 单层 Attention 以 Query 到达 PCH 为起点，归一化结果离开 PCH 为终点。初始 KV 和描述符已驻留。无 Prefill、投影、主机传输或全模型 TPOT。动态 API 限等长、同时到达且已准入的流。静态波次支持混合长度和错峰到达。
- 仅 W0 合成、W1 本地配置形状。没有可用的真实长度数据、模型权重及可用 GPU 驱动。缺 W2/W3。40960 以上的 Qwen 同形状测试归 W0。原生 BF16，模拟输入 FP16。
- D/E、R0/R3、独立 SMU 是互斥硬件。候选为 D、R0、A。B1 与最终候选同构。8/16/32/64 Lane 性能仅验证到单 PU。大长度采用等价事件加速，未逐个长点执行 FP64。数值回放从逻辑 KV 重建页内容，命令模型不携带真实数据位。不能据此证明 RTL 的每次写回均正确。
- 物理面积、时钟收敛、布线、功耗、热、每 Die 容量及可制造性均未验证。逻辑端口、SRAM/RF、控制和通信权重为 D 级假设。未统一跨设备工艺成本。容量敏感性仅筛查原计划是否可容纳，未建模重排后的刷新变化。
- 多 PCH 只做参数化 Head 划分，未确认物理拓扑、共享供电和跨 PCH Token 归约。无异构调度、Stack 比例或整机结论。
- 多流保护按 Head 收齐输入，保留上游所有权。验证范围内通过，无任意映射活性形式证明。请求吞吐与延迟来自有限确定性合成批次，没有服务 SLO 或线上分布。"""
    (d/'limitations.md').write_text(limits+'\n')
    text=f"""# ATT-EXP-06 · Att-DRAM 集成评估与架构评审

**结论**　P0 对优化后的 GEMV-PIM 没有稳定收益。对 B0 几何平均提速 3.8163×，对 B1 仅 0.9911×。30 个配对点中 P0 胜 2、平 8、负 20。采用相同的八头复用数据通路和独立校准的两档静态映射后，最终候选与 B1 在这些点上完全同构。保留适用于高共享负载的 T8，提交功能与模拟架构评审。物理冻结条件不足。

[候选参数](final_att_dram.yaml) · [资源账本](att_dram_resource_ledger.csv) · [默认预算性能](att_dram_performance_profiles.csv) · [适用限制](limitations.md) · [实验索引](raw/index.csv) · [补充索引](supplement/raw/index.csv)

## 1. 背景与目标

研究单个逻辑伪通道承载一层解码 Attention 的周期、KV 生命周期和资源成本。关键问题是常规 GEMV-PIM 也能合法利用 GQA 共享时，专门设计还剩下多少增量收益。本文的请求是一次单层调用。所有时间来自确定性事件仿真，500 MHz 是模型时钟。没有执行 Expert 路径。

## 2. 00 至 05 的证据

00 提供 FP64 参考和误差门限。01 确定 16 Lane 和时间复用。02 提供分块地址、D/E、VTB、Gather 与命令约束。03 区分共享发射 A 和独立双上下文 D。04 提供保持未归一化状态的分层归约。05 输出 T8、单槽 VTB、R0 和按 Hkv 查表的 M6。06 读取原 YAML 并核对配置。

[历史核验](calibration/history.json)覆盖七份历史清单。六个正式批次源码与产物通过。02 早期批次 20261224T072748335503Z 的 106 份清单产物仍一致，8 个源码哈希与现版本不同。正式回归采用 20261224T073313644437Z。未覆盖旧结果。

## 3. 集成架构

每个 PCH 有 4 个 BG，每组 4 个 Bank。每 Bank 有 16 个 FP16 乘法器、15 个 FP32 树加法器、1 个 FP32 累加器、2 条局部 FP32 FMA。A 的 FMA 与 QK/PV 共享发射机会。每 BG 共享 Softmax 和 Gamma。PCH 用 R0 将各 Bank 的 (m,l,o) 按最大值重标定，所有有效 Token 到齐后才做倒数、归一化和 FP32 输出。

{fig(1)}

## 4. 数据流与边界

**A 驻留**　先做容量与页表检查。起点为 Query 就绪，止于归一化结果完成 PCH 输出。16 B/周期的 PCH 单播通路按 Bank 缓存的请求、头组标签决定是否重发。QK 后发送局部 Score，经 BG 得到 FP16 权重，再执行 PV、局部 Merge、流式归约和 128 bit 输出。层输入 Query 字节与实际单播字节分列。主表不加初始控制，cold_cycles 另加完整描述符串行传输。Host 时间不参与速度比。

**B 生命周期**　已驻留初始前缀。每步先扩展页表、传描述符、写 K/V，达到可见点后发起 Attention。每步等输出后释放计算上下文，流结束时排空 VTB。初始页表预装、映射 Host ns、模型 Prefill、QKV 与输出投影、GPU 和外部 DMA 不计入。**C** 为独立拓扑假设，见第 25 节。

## 5. 强基线与公平性

| 方案 | 数据通路 | 放置与附加成本 |
|---|---|---|
| B0 | 固定 T1 GEMV，支持行命中与正常流水 | 独立校准，保留 Softmax、局部归约和输出 |
| B1 | 优化 GEMV，同 P0 的 Latch、多 Head RF、Online Softmax、D 和 R0 | 独立训练两档放置，硬件与 P0 等价 |
| B2 | T4 物理上限，缩小 RF、状态和标签 | 独立校准 |
| B3 | T8 同 P0 | M3，MHA 每组 1 Bank，GQA 至多 4，MQA 使用全部可用 Bank |
| B4 | 每 Block 送未归一化状态，无局部 FMA 或 Running State | 8 个接收 Context，上游持有至传输释放 |
| P0 | T8、布局 D、架构 A、R0 | 05 Frozen-M6 和原回退 |
| P1 / P2 / P3 | 分别替换成 E、R3、独立 SMU 双 Context | 保持 P0 放置，单独计费 |

每对都有相同有效 MAC、FP16 数据与权重、FP32 状态、命令时序、通路、物理 KV 容量和输出定义。B0/B1/B2 的 96 与 384 Token 各扫描 8 种 Bank/BG 几何，固定最高合法复用宽度，在校准点按最终周期选表。B1 是本地实现的强对照。工程内 AttAcc 系统模型缺同口径的命令级闭环，本报告不引入外部论文延迟。等面积、等功率对照缺可信参数。

## 6. 原始工作点回归

[校准记录](raw/calibration.csv)共 {len(cal)} 行，含历史完整性检查。下表按各自原始边界比较，05 回归关闭 06 新增的 Query 分发时间。

| 工作点 | 原值与复测值相同，单位为周期 |
|---|---|
| 01 Fixed / T4 / S4 | 8,238 / 2,120 / 2,952 |
| 02 D / E 4 KiB | 2,821 / 2,708 |
| 03 A / D | 50,077 / 49,680 |
| 04 Local 4 / 8 / 16 | 50,015 / 49,648 / 50,406 |
| 05 T4 / T8 | 13,355 / 8,537 |

[快慢路径](calibration/window_equivalence.csv)对 D/E × T1/2/4/8 逐项比较 106 个字段。编译内核只加速 S0、d128、整页的 8 Word 仲裁窗口，尾页和待旁路数据交回原事件引擎。保留命令、行状态、FAW、REF、未完成队列、端口与依赖。[十组命令回放](calibration/idram_replay.csv)在工程 IDRAM 检查器下通过。采样轨迹见 [P0 事件](traces/P0_events.csv)、[命令](traces/P0_commands.csv) 和 [映射](workloads/P0_plan.json)。完整长序列按事件执行，保存配置与计数器，未逐点保存巨量逐拍文件。

## 7. 数值与守恒

[集成验证](raw/functional_regression.csv) 132 组，加上[最终接口](raw/selected_numeric.csv) 6 组，共 {int(num.elements.sum()):,} 个输出元素，失败 {int(num.failed_elements.sum())}，最大绝对误差 {num.max_abs.max():.7g}，最大相对 L2 {num.relative_l2.max():.7g}。沿用 00 逐元素门限 |误差| ≤ 0.001 + 0.001 × |FP64 参考|。零范数参考使用绝对 L2。测试含 MHA/GQA/MQA、T1 至 T8、G=3/5/6/7、3 Bank、非整块、掩码、全空、极端 Score、D/E、R0/R1/R3、B4、双 Context、跨页追加与多请求隔离。

数值路径按实际页地址重建输入，遵循 FP32 树和归约顺序。每次执行检查唯一页、容量、Token 覆盖、Head 身份、状态所有权、Credit 归还和最终归一化。每步检查历史页固定、读写命令和时钟闭合。命令事件只承载地址与活动量。长期写回的位级一致性尚需 RTL 验证。

## 8. 主性能结果

Hq=32、d=128、单请求，5 种长度 × 6 种共享比例 × 12 个方案，共 360 个可执行点。下表为完整层周期，B1 同时对应本轮选出的 Extended-M6。表中 L=16,384 的 MHA、GQA-2 显式使用 512 KiB 描述符表，其他 28 点使用 128 KiB。KV 数组始终为 16 MiB/Bank。前述两点的默认预算拒绝均见[不可行表](raw/infeasible.csv)。

{wide(m[m.method=='P0'],'length','shape','cycles')}

**强基线 B1 与最终候选的共同周期**

{wide(selected,'length','shape','cycles')}

速度比为对照周期除以 P0 周期。周期降低率为 1 减该比值的倒数。下表按 30 个同边界负载等权取几何平均，不计 Host 和预装描述符。胜负以 P0 为主体，平局为精确同周期。不可行原预算尝试不以零填入。不同调度标签复用的同一执行不视为独立样本。

{tbl(pairs[pairs.category=='all'],'method count geomean worst best wins ties losses')}

默认容量 28 点 P0 对 B0 为 {gm(selected28.vs_B0/selected28.vs_P0):.4f}×，对 B1 为 {1/gm(selected28.vs_P0):.4f}×。最终候选对原 P0 为 {gm(selected28.vs_P0):.4f}×，对 B1 为 1.0000×。P0 最差对 B1 出现在 MQA、512 Token，0.9394×。缺少相对充分优化的 GEMV-PIM 的独立优势。

{fig(2)}

## 9. MHA、GQA 与 MQA

{tbl(pairs[(pairs.method.isin(['B0','B1','B2']))&pairs.category.isin(['MHA','GQA','MQA'])],'method category geomean worst wins ties losses')}

MHA 无跨头 KV 复用，P0 对 B0 的五点几何均值接近 1。共享每扩大一倍，直到八头上限，理想独立扫描次数为 ceil(G/R)。G 超过 8 后需要分批，MQA 还受参与 Bank、跨组单播与归约扇入影响。完整 MAC 为 2×Hq×d×ΣL，唯一 KV 字节为 4×Hkv×d×ΣL。物理 RD 按 32 B 突发计入。有效利用率以所有可用 Bank 的 Lane 峰值为分母，忙碌时间包含等待。

{fig(6)}

{fig(7)}

## 10. 消融与耦合

G=8、L=4,096 的分解如下。T1mode/T4mode、B3、B1 和按 Head 等齐的 Barrier 保持物理账本。B0/B2/B4、P1/P2/P3 改动硬件。B4 减少局部存储，同时将本例的状态链路字节提高 32 倍。P3 在部分 MQA 上较快，但增加 95,744 B，且 16 个点慢于 P0。单因素收益存在交互，不能相乘。

{tbl(ab,'method mode n cycles local_only increment tail state_physical hw_storage_B')}

increment 来自完整模型与独立关闭跨 Bank 归约的重跑之差，tail 为最终输出减最后局部状态。共享总线仲裁能改变局部完工时刻，负增量表示时序变化。图 8 各资源时间重叠，不能累加。P0 此例 MAC 利用率 16.27%，QK/PV 占用 95.12%。

{fig(3)}

{fig(8)}

## 11. Temporal Reuse 与 T8

T8 同硬件强制 T4，在 G≤4 的 15 点完全相同，G≥8 的 15 点全部由 T8 获胜。独立校准的物理 B2 在高共享子集相对 P0 的周期比为 {gm(h4.speedup):.3f}×。T8 相比 T4 多 117,040 B，即 32.8%。因此对 GQA-8 和更高共享保留 T8，低共享或紧预算优先考虑 T4。

{tbl(f[(f.axis=='context')&(f.batch==16)],'method tag running hw_storage_B reserved stream_limit waves cycles')}

上表 H 表示物理上限，T 表示实际模式。running 组固定每 Bank 16,640 B Running State。buffer 组固定 PCH 474,016 B，T4 可容纳 4 流，余 11,056 B 保留未用，T8 容纳 1 流。均保留合法端口。等 Buffer、等 Running State 均未证明等面积。未准入的请求排队，在下一波执行。

{fig(5)}

{fig(12)}

## 12. KV Layout

D 按 16 Token 整理 V，单槽 4 KiB/Bank。E 写入 Token-major V，读取时经 4 KiB Gather，移除 VTB 与标签。P0 在 30 点全胜 P1。四流集中写入时单槽 D 有 60 次 Spill 和 60 次 Reload，E 适合持续冲突。D 扩为四槽可消除本例冲突，资源需另付。维持默认 D，未部署双布局。

{tbl(life[life.tag=='hot'],'method slots hw_storage_B spills reloads spill_bytes reload_bytes per_step')}

{fig(13)}

## 13. Bank 并行度与供数

S0 单返回域，S1 每 BG 一域，S2 每 Bank 一域。后两者还使用区分组间与组内的时序。三者共享命令、队列、激活窗口与刷新。现有端口和增加的 4/16 路资源分别计费。128 Token 层可能分配 16 个 Bank 但只激活 8 个。以下为 L=512、Hq=8、Hkv=2、两组共用相同 Bank 集的完整层实测，返回口各 16 B/周期。

{wide(act[(act.axis=='matched')&(act.link==16)],'active_banks','supply','bandwidth')}

S0 在 4 Bank 达 10.40 B/周期，16 Bank 为 10.19。16 Bank 的 S2 为 10.65，仍受共享命令等资源限制。4/8/16/32 B/周期扫描见[供数表](raw/supply_sensitivity.csv)。本例不支持仅通过增加返回口获得近线性扩展。全部主基线固定 S0，未对所有架构在其他拓扑重排，不能证明排名与供数无关。

{tbl(r('mac_lane_sensitivity'),'mode lanes bw qk_cycles pv_cycles total_cycles')}

Lane 对照回放 01 单 PU、G4、32 Token、8 B/周期、固定字宽与 RF 接口。32/64 Lane 的装配与供数限制抵消了更多乘法器的潜力。16 Lane 是当前复用折中，仍缺整层多 Lane 联合验证。

{fig(15)}

## 14. Softmax、Merge 与 SRNU

{wide(units[units.axis=='units'],'tag','method','cycles')}

短点为 G8、L512、16 Bank。R0 的 1 槽 FIFO 明显受阻，4→8 槽收益已缩小。4→8 个归约 Context 使 30,089 降为 28,296 周期。相同点 R1、R3 各为 27,443 和 27,482，Barrier 为 32,698。主矩阵 P2 有 14 胜、11 平、5 负，增加 18,688 B。集中 R0 有高扇入瓶颈，通用候选仍保留单一 R0。

{wide(long,'tag','length','cycles')}

保持共享发射 2 FMA、BG EXP 2、队列 4、MAX/SUM 4、128 bit 总线和 Early Gamma。长点的单 EXP、单 FMA、Late Gamma 有局部优势，现有样本不足以证明 2 Lane 或 Early 最优。SRNU 保持 4 FMA、4 Context、4 FIFO、256 bit。复用 FMA 做归一化可省 4 乘法器，4,096 点增加 121 周期。保留已有并行乘法路径，当面积权重更高时应重新评估。MAX/SUM 宽度沿用 03。

{fig(14)}

## 15. 映射泛化与控制

05 表未改动，仅在 Hq32、d128、单流、S0、16 B/周期、16 Bank、D、R0、L=128/512 使用。其他形状先用 M3，失败才尝试有界搜索。RawM6 为强行外推诊断，Tuned 为 06 仅 96 点校准，Extended-M6 独立用 96/384 两档，L≤256 用短档。表项只来自[独立训练集](raw/static_training.csv)，未用测试集改写。S²R 仅保留离线对照。未见长度中以下数据为 M3 周期除以方案周期。

{wide(mp[(mp.tag=='')&(mp.G==32)],'length','method','gain_vs_M3')}

17 组未见长度与共享组合，Extended-M6 对 M3 为 {gm(unseen.gain_vs_M3):.4f}×，最差 {unseen.gain_vs_M3.min():.4f}×。RawM6 在 L=32,768 的 MQA 降至 0.894×。小型有限 Oracle 穷举给定几何下的 1/2/4/8 Bank 与合法 T，再纳入 M3 和 S²R 实际计划，9 组 M3 均达集合内最短，S²R 最大差距 {r('finite_oracle').query("method=='SSR'").gap.max():.2%}。无全局最优保证。

{wide(mp[mp.tag!=''],'tag','method','gain_vs_M3')}

d64/256、Batch4 等额外点只作外推诊断。32 KiB/Bank 下固定两 Bank 计划不可行，候选回退 M3，实测 54,195 周期。非均匀容量的四请求见[逐 Bank 分配](raw/selected_capacity_fallback.csv)。缺项均为未运行或不可行。最终接口对 30 点全部匹配 B1 页表及计划，其中 7 点重跑并核对周期。最终 API 的 policy.default 决定新页放置，hardware.selector 保留 05 回退入口。当前 12 项表按 64 B/项计 Host 存储 768 B。

{tbl(ctrl,'length placement_ns lookup_ns meta_B cold_control')}

上表为 05 策略在 06 接口的首次映射、驻留对象引用均时与冷启动传输。最终策略[查表记录](raw/selected_replay.csv)的初始中位数 {sel.placement_ns.median():,.0f} ns，驻留查询中位数 {sel.lookup_ns.median():.1f} ns。原始索引 resident_ns 是调度策略微测。均为受 Host 负载影响的软件计时，与 PU 周期分列。逐步页表更新、描述符字节和控制时间见[逐步记录](raw/continuous_decode.csv)。

{fig(23)}

## 16. 真实形状与长序列

核验本地 configs/qwen3_30b_a3b.yaml 的 Qwen3-30B-A3B 为 32/4/128、48 层、最大位置 40,960，文件注明官方配置下载 BLOCKED。此处仅用形状，数值由 BF16 改为 FP16。形状与位置范围符合者列 W1，其余列 W0。无真实请求权重或混合平均。MHA/MQA 均为合成。W1 不足以推断真实调度行为。

{tbl(q[q.method=='P0'],'length cycles read_bytes query_B state_physical useful')}

以下仅列默认表容量 P0。横线表示该实验预算下无合法点，不能推断性能。131,072 Token 的 MQA 实际执行 25,635,313 周期，KV 为 64 MiB。L=16,384 的 MHA 虽刚好占满 256 MiB，页表超过 128 KiB。若只扩容描述符到 512 KiB，每套账本增加 393,216 B。

{wide(f[(f.axis.isin(['main','length']))&(f.method=='P0')&(f.tag!='expanded')],'length','shape','cycles')}

{fig(4)}

{fig(16)}

## 17. 动态 KV 与连续 Decode

初始前缀已驻留，保留 Bank 页、DRAM 行和刷新时间，按 16 B/周期更新控制。D 支持 Pending Tile Bypass、整块 Flush、Spill/Reload，E 计入即时写入和 Gather。每步计算上下文在输出完成后释放，无额外释放指令延迟。以下为 P0，per_step 是单层 Attention 子系统周期，attention 已包含 tail。Host 控制不并入。

{tbl(life[(life.tag=='Qwen3')&(life.method=='P0')],'initial generated append attention tail drain update_B host_step_ns per_step')}

L=4,096 连续 64 步，D 的 51,926,370 周期包含 20,262 周期维护、16 次 Flush、491,520 B 旁路，E 为 55,367,465 周期。末步完整 Tile 时 Drain 可以为零。四组新映射复验如下。

{tbl(r('selected_decode'),'initial generated n bg cycles per_step drain read_bytes write_bytes')}

显式迁移测试为 128 Token、G8、单 KV、原 1 Bank、静止点写时复制至 4 Bank 后追加 4 步。保留旧页直至新页完成，以 1 KiB 缓冲逐块搬运，包含 RD/WR 和描述符更新。该例收益依赖刻意受限的起点，默认禁用迁移。

{tbl(r('migration'),'action moved_B migration drain cycles per_token')}

{fig(9)}

## 18. 固定预算多请求

合成组 Hq8/Hkv1，T4 模式、每组两个 Bank，均匀 65 Token、混合 33/65/97、错峰、热点和不均匀容量。FIFO、轮转、Block 交错、同到达短请求优先 balanced 与部署策略逐一对照。一次保留所有 KV 页。固定组只准入一流，额外请求排队分波。扩容组按 Batch 配置 Running State 与标签，保持 VTB 和 PCH Context 上限。32 流扩容账本达 2,664,352 B。

{tbl(scale[(scale.batch==32)&(scale.scenario=='mixed')],'budget method rps mean_latency max_wait mean_slowdown fairness')}

固定预算下，同到达短作业优先减少平均延迟，吞吐有小幅牺牲。slowdown 相对相同长度的独占执行，Jain 对各请求延迟倒数计算。最大等待从到达至首次启动，均值含排队。有限确定性批次不足以报告服务 P95/P99。W1 固定组使用实际最大 T8 和单流预算。Batch=1 使用 05 表，Batch>1 走 M3，放置变化也是吞吐差异来源。错峰 W1 为 64/128/192 Token、每 2,000 周期到达，单列于[到达记录](raw/arrival.csv)。

{tbl(r('w1_fixed'),'batch waves rps mean_latency max_wait fairness hw_storage_B')}

{fig(10)}

{fig(11)}

## 19. 硬件账本

单 Bank 每活跃 Head 预留 Query 256 B、权重 64 B、Score 128 B、标量 8 B、Block Output 512 B、每流 Running State 520 B。每个 32 Token 的 KV 页组 16 KiB。权重和局部输出页各计一次。账本包含队列、标签、路由、读写端口、PCH 128 KiB 表和 1 KiB 搬运缓冲。端口是分组件读写接口之和，无物理 Macro 假设。

{tbl(hw[hw.method.isin(['B0','B1','B2','B4','P0','P1','P2','P3'])],'method bank_B bank_total_B running query_rf weight_rf scores scalars outputs dots accum tags hw_storage_B ports')}

18,830 B 是 05 的 Bank 本地口径，另计 1,040 B 两槽发送缓冲后为 19,870 B。BG 级 2,816 B/组，PCH 级 144,832 B，合计 474,016 B。16 个 Bank 共 256 FP16 乘法器、240 FP32 树加法器、16 个累加器、32 Local FMA，另有 8 EXP、4 SRNU FMA、1 倒数和 4 归一化乘法器。控制表中逻辑标签按集中式账本汇总。逐项数量、位宽、层级与端口见[全硬件表](raw/hardware_resource_ledger.csv)和[硬件索引](hardware/catalog.json)。

## 20. 物理实现检查

只读检查 expert_pu_v3、expert_die_phase_b、expert_ecg_granularity 等本地材料，已有容量和单元计数无法建立同节点 FP32 FMA、SRAM 或阵列面积。未发现可用于本设计的目标 RTL、库、射频或存储 Macro，环境缺 Yosys、Icarus、Verilator。未执行综合、布局布线或时序签核。LLMSimulator 的 FGDRAM/HBM2E 功耗口径无法直接迁移至内部供数。本阶段不推断 mm²、W、温度或每 Die 容量。

## 21. 面积与证据等级

按 D 级新增资源代理计价。04 的参考权重为每逻辑端口 0.02、互连位 0.0002、FMA 0.06、EXP 0.1、倒数 0.12、归一化乘法 0.025、控制项 0.01。06 将每个 PU 乘法器、树加法器和累加器各计 1/32，存储每字节 0.00001、0.0001、0.001 三档。FP16 与 FP32 的权重为假设。原有外围复用抵扣设零，集成布线、ECC、供电、冗余与工艺转换未量化。绝对误差未知。

{tbl(hw[hw.method.isin(['B0','B2','P0','P1','P2','P3','B4'])],'method area_PU area_RF area_KV_buffer area_Softmax area_Merge area_SRNU area_State area_Controller area_Interconnect area_proxy')}

{fig(17)}

## 22. DRAM 容量

以普通 DRAM 面积 1、阵列 0.70、固定外围 0.30 为情景，P0 新增面积占原阵列 0/5/10/20/30%，其他按新增代理相对 P0 缩放。A 保持总面积，阵列行数按 16,384 × 剩余比例向下取 256 行的整数倍，每行 1 KiB。B 保持 256 MiB/PCH，总面积为 1 + 0.70 × 相对损失。二者均为逻辑组织情景，取整步长尚无实际 Subarray 依据。实际净损失未知。

{tbl(cap[(cap.model=='A')&(cap.assumed_share==.1)&cap.method.isin(['Normal','B0','B1','B2','P0','P1','P2','Lane8','Lane32'])],'method added_array_ratio rows_per_bank capacity_bank capacity_pch capacity_loss')}

10% 情景下 T8 留 228 MiB，T4 留 232 MiB。D 与 E 的微小差异被行取整吸收。主性能用 B。A 的可行性以每个计划最大 Bank 页尾为准，扩容描述符额外计入代价。容量不足点没有可用吞吐。该筛查没有假设减少存储能提升速度。

{fig(18)}

## 23. 能耗与功率

[活动表](raw/energy_activity_count.csv)记录命令、位数、算术、Buffer 和链路。计费为无量纲假设。DRAM 项为 12ACT + 6PRE + 4RD + 4WR + 96REF + 0.005×阵列位数，整项权重 0.25/1/4。背景每周期 0.05。FP16 乘 0.02、树加和累加 0.03、FMA 0.08、EXP 0.15、倒数 0.2，其他标量 0.02。局部存取每字节 0.004，内部链路每位 0.001，命令与发射控制各 0.02。命令不重复收取数据线能量，阵列搬移和内部连线分开。树加按一次发射启用 15 加法器估算，RF 按操作数估算，包含尾块误差。最后一步并入 Drain。A 不收取预装描述符。

G8、4,096 Token 三档代理如下。EDP 为代理总量乘周期，power_proxy 为代理除周期。它们只反映权重下的相对关系。缺可信能耗标定，图 22 留空。

{wide(eng[(eng.axis=='main')&(eng.G==8)&(eng.length==4096)&eng.method.isin(['B0','B1','B2','P0','P1','P2'])],'method','dram_weight','energy_proxy')}

{fig(19)}

## 24. 综合效率

对每个同形状、长度和容量情景，先检查相同逻辑 KV 与逐 Bank 分配，再按周期、增加资源、能耗代理最小和可用容量最大求[非支配集合](raw/pareto_front.csv)。多请求另外按吞吐、平均延迟、资源比较[调度前沿](raw/multistream_pareto.csv)。图 21 只投影性能与容量两维。G8、1,024 Token 对照中 B4 有较高的单位成本吞吐，4,096 时已出现大幅上送流量，不能从单截面去掉本地 Merge。每可用字节吞吐仅为补充指标。

{fig(20)}

{fig(21)}

## 25. 多 PCH 参数研究

Scope C 按 Hq32/Hkv8 的独立 KV 头组切分，1/2/4/8 个逻辑 PCH，每组固定四 Bank。组内覆盖完整 Token，独立归一化。各分片同构，只仿真一个完整分片并按各自就绪时间调度。共享输入与输出各一条独立 8/16/32 B/周期通路，输入顺序注入描述符与 Query，再计本地描述符、Bank 分发、命令、计算、归约和输出。输出按 Head 顺序串行回收。16 B/周期下，8 PCH 相对同边界单 PCH，L128 为 6.32×，L4096 为 7.99×。没有跨 PCH 共享命令干扰和 Token 归约，不能外推物理 Die。

{fig(24)}

## 26. 失败与反例

本次开发首批在校准前因缺少 defaultdict 导入停止。第二批 32 流混合长度和错峰共七个配置出现 PCH 上下文互锁。部分 Head 等待其他 Bank，所需 Bank 又等上游槽位释放。06 对 R0 多流且 G 大于执行模式宽度的路径增加按 Head 齐备准入，载荷保留在 Bank，所需参与位图由描述符控制预算承担。最终批次全量重测，未沿用中止批次输出。此保护会抑制流式重叠。

另有 53 条[预算拒绝记录](raw/infeasible.csv)，含 24 条默认表限制、26 条长度扩展失败和 3 条小容量映射失败。分配器失败仅说明当前候选无法放置。B1、B4、P2 和 P3 都有胜过 P0 的负例。G1 无复用收益，T8 还增加驻留成本。强基线与最终方案同构，不能据此声称专用硬件整体优越。

## 27. 十一项架构决定

{tbl(r('architecture_selection'),'item choice support')}

沿用既有计算与存储。改动为独立训练的两档简表，以及并发多批头组的安全准入。采用简表是因为默认预算的 28 个点中 19 点改善、8 点相同、1 点略退，且表外 MQA 直推存在明显损失。原表完整保留为 P0 对照。相同 30 点上最终候选对 B0 为 {gm(selected.vs_B0):.4f}×，默认预算 28 点为 {gm(selected28.vs_B0):.4f}×。资源与映射均可由[候选配置](final_att_dram.yaml)恢复。

{fig(25)}

## 28. 实验局限

{limits.split(chr(10),2)[-1]}

## 29. 冻结状态

**ready_for_review**。Level 1 功能、Level 2 模拟架构提交审核。Level 3 只保留参数化 D 级模型，缺与 Expert 相同的工艺和物理成本口径。Level 4 未满足。权限范围为复现和只读消费，本批次无正式物理批准。

起始保护摘要 `{cfg['frozen']}`。{read(d/'measurement_audit.json')['files'] if (d/'measurement_audit.json').exists() else '全量'} 份受保护文件在测量阶段核验，发布后再次核验。冻结状态记录载荷摘要，冻结清单逐项列出哈希，最终 manifest 包含前两者并排除自身。每个实验点通过 case_id、id、timing 分别关联索引、输入、事件检查点。共享事件的等效硬件配置仍按实际最大值计费。

## 30. 后续实验接口与复现

在工程根目录执行。以下示例读取本批候选，展示单个常驻请求与动态第一步。静态调用可独立重放，连续生命周期使用新的持久实例。

```python
from att_dram.integrated.final import InitializeAttDRAM, AttDRAMWorkload
bundle = "att_dram/results/ATT-EXP-06/{d.name}"
w = AttDRAMWorkload(hq=32, hkv=4, dim=128, length=128, batch=1,
                    request=0, layer=0, step=0, arrivals=(0,), residency="prefilled")
a = InitializeAttDRAM(w, bundle, model_id="Qwen3-30B-A3B")
a.AllocateKVCache()
plan = a.SelectMapping()
a.ExecuteAttention()
resident = a.ExportPerformanceResult()
a.ReleaseContext()
b = InitializeAttDRAM(w, bundle)
b.AllocateKVCache()
b.AppendKV()
b.ExecuteAttention()
b.ReleaseContext(drain=True)
step = b.ExportPerformanceResult()
resources = b.QueryResourceUsage()
```

metrics 给出局部与最终时间、尾部、输出与命令。requirements 给出命令和供数速率、输入输出字节、状态峰值和容量。activity 与 energy 为最近一步及可选 Drain，elapsed_lifecycle 与 cumulative_commands 给出动态累计量。hardware_budget 可显式修改容量、流数和表预算，改动后需重新计费。超出限制抛出 ValueError。底层 att_dram.integrated 的默认接口仍用于复现 P0，最终方案使用上面的 final 入口。

```bash
.venv/bin/python -B -u -m att_dram.experiments.run_att_exp_06
.venv/bin/python -B -m att_dram.integrated.audit att_dram/results/ATT-EXP-06/{d.name}
```

第一行新建独立批次，第二行只读复核本批。可通过 --measure 和 --publish 目录分阶段执行。Host 用时、时间戳与批次名可能变化。此前 00 至 05、Exp-DRAM 与外部依赖位于同一工程。未执行 Attention–Expert 联合调度或堆叠配比实验。
"""
    (d/'ATT-EXP-06_report.md').write_text(text)
