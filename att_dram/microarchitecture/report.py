"""Chinese decision record, generated from completed tables."""
import pandas as pd


def report(root,spec,counts,units):
    h, v, costs = spec['hardware'], spec['matrix'], spec['cost']
    g0, bw, active = v['baseline_group'], h['bw'], v['max_active']
    core = ['F1',f'T{active}',f'S{active}']
    def read(key):
        return pd.read_csv(root/'raw'/(key+'.csv'))

    def compare(df,x,col='total_cycles',order=core):
        return df.pivot_table(index=x,columns='mode',values=col,aggfunc='first')[order].reset_index()

    base = read('pu_performance')
    key = base[(base.g==g0)&base['mode'].isin(core)].set_index('mode').loc[core].reset_index()
    f,t,s = [row for _,row in key.iterrows()]
    select = read('architecture_selection')
    grid = read('selection_grid')
    iso = grid[(grid.g>=active)&(grid['mode']==core[2])]
    reg = read('functional_regression')
    cal = read('calibration').query('check=="ideal"')
    buf = read('buffer_sensitivity')
    buf = buf[buf.bw==bw]
    direct = read('accumulator_sensitivity')
    subset = direct[direct.feedback==h['feedback']]
    bandwidth = read('bandwidth_sensitivity')
    reuses = read('reuse_degree_sensitivity')
    length = read('sequence_length_sensitivity')
    actual = read('candidate_check').query("pu=='temporal'")
    compact = actual.pivot(index=['g','bw','mode'],columns='variant',values='total_cycles')
    delta = (compact.compact_four_dots/compact.baseline-1).abs().max()
    extra = read('area_sensitivity')
    views = read('iso_area')
    energy = read('activity_sensitivity')
    lines = []
    def add(x):
        lines.append(x.strip()+'\n')
    def table(df, cols=None, names=None):
        if cols:
            df = df[cols]
        labels = names or df.columns
        def fmt(x):
            if pd.isna(x):
                return '—'
            if isinstance(x,float):
                return f'{x:,.0f}' if x.is_integer() else f'{x:.5g}'
            return str(x)
        add('| '+' | '.join(labels)+' |\n'+'|---'*len(labels)+'|\n'+'\n'.join(
            '| '+' | '.join(map(fmt,row))+' |' for row in df.itertuples(index=False,name=None)))
    def fig(name,caption):
        add(f'![{caption}](figures/{name}.png)\n\n[{caption} · SVG](figures/{name}.svg)　[配套数据](figures/{name}.csv)')

    add(f"""# ATT-EXP-01　共享感知 Attention PU 微架构评估

**候选建议　16 Lane Temporal，最多 4 个活动 Head，保留单 Head 模式与独立点积交错。** 在选定的 GQA-4 工作点，T4 与 S4 都读取 {t.kv_words} 个物理字，分别用 {t.total_cycles:,} 与 {s.total_cycles:,} 个 PU 周期。T4 比 S4 少用 {1-t.total_cycles/s.total_cycles:.1%} 的周期，较 F1 的局部加速为 {t.speedup_fixed:.2f}×。在 4 B/周期且至少 8 个 Head 共享 KV 时，T8 值得单列评估。

这是在给定接口、调度与端口假设下得到的候选。所有周期仅包括单 Bank 的 QK 与 PV。没有物理测量、综合面积或完整 Attention 延迟数据。

## 1. 背景和研究问题

异构 HBM-PIM 中，多个 Query 可共享 K/V，但各自仍需独立的 Query、指数权重与累加状态。实验区分节省读字与缩短执行时间，检查反馈、部分和端口、输出反压、Lane 数和带宽如何改变两者关系。范围限定在 Decode 的 Bank-local PU。

## 2. 复用 ATT-EXP-00

读取 {spec['previous']} 的 manifest，核对其源码和全部产物 SHA-256。沿用原始输入生成器、KVCache、FP32 归约树与部分和累加、BG 指数权重、状态归并和 FP64/FP32 参考。周期路径记录行、Tile、偏移、有效 Lane、Head 和累加槽位。回放时按目的地址还原向量，检查每个有效元素恰好覆盖一次，无效位置覆盖为零。PV 直接消费旧模型生成的 FP16 权重，分母与 PV 使用同样的舍入。旧功能模块未改动。

## 3. 统一计算阵列

F1 为固定树、单路末端累加。T 后缀表示同一字依次供给的最大 Head 数。S 后缀表示分段数，同一子字同时送往多个 Head。三者均允许预取、独立点积轮转和部分累加。默认每 Head 有 {h['dots']} 个独立点积槽。T4 可在连续四次访问中复用一个字。S4 在一个字内依次广播四组子字，每次产生四个独立结果。

## 4. 事件模拟器与假设

|候选项|设定|
|---|---|
|时钟与格式|{h['frequency_mhz']} MHz 假设，FP16 输入与权重，FP32 归约、Score、累加|
|形状|d={h['dim']}，B={h['block']}，V Tile={h['tile']}，{h['lanes']} Lane|
|请求|{h['word']} B/字，{bw} B/周期，请求延迟 {h['latency']}，II={h['read_ii']}，最多 {h['outstanding']} 个未完成请求|
|返回路径|{h['prefetch']} 个 FIFO 字，{h['latch']} 个 Latch，单字提升，满时反压|
|算术|乘法延迟 {h['mul']}，树每级 {h['add']}，分段出口额外 {h['tap_delay']}，乘法/树 II={h['mul_ii']}/{h['tree_ii']}，反馈 {h['feedback']}|
|本地存储|{h['buffers']} 页，RF {h['rf_ports']}×{h['rf_width']} B 读，独立 {h['rf_load']} B 装入，访问延迟 {h['access']}，累加 {h['acc_banks']} Bank，结果每方向 {h['result_ports']}×{h['result_width']} B，写队列 {h['retire_queue']} 向量|

- 请求按发射间隔和在途信用预订。返回数据从请求延迟结束后按整字串行传输，耗时 ⌈字节/BW⌉，FIFO 从首拍占用至进入锁存器。锁存字保持到最后一次使用。宽向量跨字时逐字拼接到一个额外寄存器，不能提前覆盖。
- QK 按 Token 行分窗，PV 按 Tile、Feature 窗口执行。每个窗口只交错有独立累加槽的点积。跨 Tile 先写部分输出，下一 Tile 从同一页读回。每页只容纳一个 Head 批次，写回完毕释放。输入装入与另页计算可重叠。Score 和最终输出由外部在页释放时接收，未为外部消费者增加时序。
- 每个阶段从空流水开始。MAC 发射前按未来的归约和累加时刻预订资源。相邻 Head 按编号对累加 Bank 取模，冲突向量串行分拍，反馈从末拍计算。结果队列无信用时提前阻塞发射。RF 采用条带化读端口，表内冲突来自聚合宽度或累加 Bank 映射，不包含未建模的物理 SRAM 布线。
- 发射空隙按顺序归因。乘法 II、归约 II、首次等待或后续取数、上下文输入、RF 读、累加写端、RAW 或槽位释放、部分输出读取、结果反压依次推进最早发射时刻，每次只记录新增等待。合并占用与末尾排空另记。发射数加所有互斥项恰等于总周期。fifo_wait、write_wait 是可重叠诊断，不能再相加。尾部空槽计入发射 Lane 损失。
- CPU 确定性离散事件模拟，不以标称频率外推实际器件频率。环境与命令见 [manifest](manifest.json)，参数见 [快照](config_snapshot.yaml)。

## 5. 下界、理想校准与约束检查

单 KV 组的有效 MAC 为 2GBd，有效 KV 字节为 4Bd⌈G/R⌉。每个 K 行和 V Tile 的每个 Feature 独立字对齐，全无效字跳过。总周期下界为 max(⌈MAC/M⌉, ⌈传输字节/BW⌉)。它未计入请求延迟、分段尾部及端口等待。校准 A 预装 RF、开放端口、反馈 1、接口 32 B/周期，独立测量首末发射间跨度。""")
    table(cal,['mode','qk_macs','pv_macs','kv_words','transferred_kv_bytes','compute_lb','issue_span','warmup','drain','total_cycles'])
    add(f"""三者均达到 2,048 个有效发射周期。保留的启动、排空解释了总周期差异。校准 C 在事件预订时检查互斥、在途、带宽、槽位、反馈时间、写回字节和完成边界。另有 {units} 项[独立测试](unittest.txt)。开发中发现向量写回数不能直接与标量结果数比较，已按 FP32 写回字节校验。新点积等待旧槽释放另列 context，避免归为同一结果的 RAW。

## 6. 数值与操作计数回归

固定 seed={reg.seed.iloc[0]}，32 个 Query、8 个 KV、129 Tokens，按 8 个组汇总计数。所有模式与阶段 00 同模式逐位一致，逐元素通过两级参考阈值。""")
    table(reg,['case','mode','macs','kv_bytes','kv_words','bit_exact_00','max_abs','fp32_max','nan_count','inf_count'])
    add("""max_abs 相对 FP64，fp32_max 相对 FP32。独立测试另含带孔掩码、d=67、G=5、不同 Lane、部分累加与 R=8。性能扫描使用通过回放验证的命令结构，未为每一行性能数据重跑神经网络数值计算。

## 7. 基础比较与搬运

下表为同一 GQA-4 完整块、同一物理接口和 16 Lane 的 Iso-MAC 对照。T4、S4 同时满足 Iso-Context。""")
    table(key,['mode','qk_cycles','pv_cycles','total_cycles','lower_bound','throughput','utilization','speedup_fixed','speedup_temporal'])
    table(key,['mode','useful_kv_bytes','transferred_kv_bytes','kv_words','operand_delivery_bytes','query_rf_bytes','weight_rf_bytes','accumulator_bytes'])
    add(f"""即使读字缩减，乘法端仍需每组 {t.operand_delivery_bytes:,} B 的内部 KV 投递。operand_delivery_bytes 包括发射向量中的对齐槽，实际有效元素量另见 macs×2。下表为单 KV 组工作周期，G=1、2 等点在大 R 下保留尾批成本。""")
    table(compare(base,'g',order=['F1','T1','T2','T4','S1','S2','S4']))
    for name,title in [('fig01_traffic','图 1　有效与传输字节'),('fig02_cycles','图 2　单组 PU 工作周期'),('fig03_utilization','图 3　有效利用率')]:
        fig(name,title)
    add("""## 8. 带宽敏感性

固定默认请求延迟的模拟周期如下。""")
    table(compare(bandwidth[bandwidth.latency==h['latency']],'bw',order=['F1','T2','T4','S2','S4']))
    add(f"""对齐且无尾批时，维持满载的理想需求为 2M/R B/周期。16 Lane 的 R=1/2/4/8 对应 32/16/8/4 B/周期。T4 达到供数平衡后继续增宽主要影响启动。高带宽下延迟和在途信用仍可能限制供数。最高带宽下 F1 在最短和最长请求延迟间从 {bandwidth.query("mode=='F1' and bw==32").total_cycles.iloc[0]:,} 变为 {bandwidth.query("mode=='F1' and bw==32").total_cycles.iloc[-1]:,} 周期。""")
    fig('fig04_bandwidth','图 4　请求延迟与吞吐独立变化')
    add("""## 9. 累加反馈与流水线

在 32 B/周期下，单点积直累加、独立点积轮转、每 Head 四份部分和及四字锁存窗口分别扫描反馈 1–5。下表截取默认反馈，RAW 与独立槽位等待分开。""")
    table(subset,['variant','mode','total_cycles','raw','context','extra_adds','merge','merge_service','acc_bits'])
    raw = compare(direct.query("variant=='direct'"),'feedback','raw')
    table(raw)
    add(f"""T4 单点积在反馈 1–4 时各 Head 依次访问，反馈 5 时暴露 RAW。F1 的独立 Token/Feature 同样可以隐藏反馈。S4 在两字窗口内只能交错两个尚未消费完的子字流，扩大窗口可以减少 RAW，同时会改变集中写回压力。部分和在末尾借用累加器串行合并，额外服务拍、发射停顿和状态容量分别记录。乘法延迟 1–4 与每级加法延迟 1–5 共测试 {counts['pipeline_sensitivity']} 行，详见 [流水线表](raw/pipeline_sensitivity.csv)。""")
    fig('fig05_feedback','图 5　反馈与依赖优化')
    fig('fig06_stalls','图 6　互斥周期分解')
    add(f"""## 10. 本地端口与上下文

G={v['reuse_group']}、带宽 {bw} B/周期，各行只调整指定资源。wide_spatial 对所有 PU 都提供四字锁存和 16 B 结果端。""")
    table(compare(buf,'variant'))
    add(f"""在 GQA-4，T4 每次跨 Tile 的总读、写各 {t.partial_reads:,} B，活动页的部分结果占 {t.partial_capacity:,} B，原位使用输出页。完整系统账本按每 Head 一份 Q、双份 Score/Weight/输出、Running 三元组及两组块标量计，得到 2,200 B/Head。R=1/2/4/8 为 2,200/4,400/8,800/17,600 B。PU 另算预装页、累加槽、锁存、队列，不能把系统账本再叠加到 PU 面积上。""")
    table(compare(reuses,'bw',order=['T1','T2','T4','T8','S2','S4','S8']))
    add("T8 相比 T4 使完整上下文加倍。在 4 B/周期可以进一步减少供数等待，在默认带宽下增加的预装成本无法由节省读字抵消。S8 每拍可产生八路结果，在四个累加 Bank 上需分拍。")
    fig('fig07_reuse','图 7　复用度与收益饱和')
    add("""## 11. MAC Lane 与序列边界

以下四组分别固定全部供数条件、仅缩放物理字、同比例缩放字与有效带宽、再同步缩放 RF 读写。各组保留原 V Tile 宽度。""")
    table(compare(read('mac_lane_sensitivity'),['variant','lanes']))
    add("""固定接口时大阵列需要跨字拼接，PV 的单个 Feature 在 16 Token Tile 内也无法填满宽向量。同步增宽物理字可能多搬运填充。组合扩展的收益同时依赖 RF 和供数，不能归于 Lane 数单项。""")
    fig('fig08_lanes','图 8　四种 Lane 扩展口径')
    table(compare(length.query("variant=='length'"),'length'))
    odd = length.query("variant=='odd_tail'")
    add(f"""以显式排空为 Block 边界，短序列 33 和 129 的逐块事件执行与缓存版全字段相等。长序列按有效掩码相同的独立块复用完整事件摘要，每块保留填充与排空，余块按实际长度重算。另执行 {len(odd)} 个 G=5 尾批用例，含 d=130 和三档 Block，发射 Lane 有效比例最低为 {odd.issued_lane_util.min():.2%}。不代表允许跨块重叠时的吞吐。

## 12. 资源、符号成本与活动

资源计数中保留完整重构树。分段缩短本次有效路径，不减少安装的树加法器数量。""")
    table(key,['mode','multipliers','tree_adders','acc_adders','acc_bits','latch_bits','query_bits','weight_bits','score_bits','output_bits'])
    table(key,['mode','dedicated_bits','shared_bits','running_reserved','scalar_reserved','broadcast_mux_bits','tap_mux_bits','read_ports','write_ports','controller_bits'])
    add(f"""Running 和 Scalar 预留列单位为字节。其余存储列为 bit。控制状态只估算计数器、有效位与槽位状态，未含布线和综合逻辑。未找到可迁移的工艺库、已校准面积能耗模型或可用的 Yosys 综合链。

采用乘法器权重 1，加法器权重 {costs['adder']}，存储 bit 权重 {costs['bit']}，选择器 bit 权重 {costs['mux_bit']}，读写端口各 {costs['port']}，控制 bit 权重 {costs['controller_bit']}。总成本为各项数量与权重的乘积之和。专属和共享缓冲均计入，未计预留状态。相同有效工作负载 G=8、固定接口，在各假设预算内分别选择每类周期最小的可行设计，允许调整 Lane 数和 R。下表为中间权重示例。""")
    table(views[(views.bit==costs['bit'][1])&(views.mux==costs['mux_bit'][1])],['budget','family','feasible','mode','lanes','cycles','cost'])
    add(f"""[参数化等预算表](raw/iso_area.csv)与 [效率表](raw/area_sensitivity.csv) 共涉及 {len(extra)} 个设计及权重组合。所有成本均无量纲。活动代理按每个有效 MAC 计 1、每次树加或累加计 {costs['energy_add']}、本地字节计 {costs['energy_local_byte']}、额外广播字节计 {costs['energy_broadcast']}，再改变 KV 传输字节权重。下表为默认带宽的代理值，未含漏电与时钟。""")
    table(compare(energy[energy.bw==bw],'kv_weight','score',order=['F1','T4','S4','T8','S8']))
    add("这些权重下没有观察到 S4 抵消额外开销的稳定收益。真实等面积效率、能耗与频率仍需工艺和综合数据。")
    fig('fig09_resources','图 9　分量纲资源')
    fig('fig10_cost','图 10　无量纲效率敏感性')
    add(f"""## 13. 瓶颈与时序

GQA-4 中 F1 的供数等待为 {f.memory:,} 周期。T4 有 {t.raw} 个 RAW 停顿，S4 有 {s.raw} 个，另有 {s.buffer_read} 个读端等待。S4 的写回排队合计 {s.write_wait} 个向量等待拍，其中部分被计算覆盖。下图分别截取首次最终写回附近的窗口，空行代表窗口内没有该事件。完整事件表见 [traces](traces/)。""")
    for m in core:
        fig('fig11_'+m,'图 11　'+m+' 时序')
    add(f"""## 14. Attention 类型与统一配置

单组扫描用 G=1 表示 MHA，G=2/4/8 表示 GQA，G=16/32/64 表示 MQA。聚合另构造相同 Query 总数的三种完整配置，GQA 的 KV 数大于一，MQA 只有一个 KV。下表固定 Hq={v['total_heads']}，列出所有组的 PU 工作周期之和。该量未考虑组间并行或排队，不能用作层延迟。""")
    layer = read('layer_aggregate')
    table(compare(layer[layer.heads==v['total_heads']],['attention','g','kv_heads'],'sum_bank_work'))
    add(f"""## 15. Temporal 与 Spatial 的直接对照

固定 16 Lane、同等四 Head 上限和相同外部供数，在 G≥4 的 {len(iso)} 个带宽、共享与反馈组合里，S4 严格快于 T4 的点数为 {(iso.speedup_temporal>1).sum()}，S4 对 T4 的加速范围为 {iso.speedup_temporal.min():.4f}–{iso.speedup_temporal.max():.4f}×。相同读字数没有保证相同的反馈距离。给 S4 更多锁存和输出带宽可明显收窄差距。局部宽阵列或极窄 RF 个案中 S4 可能更快，尚未形成足以支持 Hybrid 的稳定互补区间。

## 16. 适用范围与局限

所有结论依赖有序请求、有限预取、窗口内固定轮转、部分输出原位写回和独立阶段。未搜索所有合法的乱序调度。接口只描述有效供数，无 DRAM 命令、行冲突或刷新。未计入 BG Softmax、SMU、SRNU、跨 Bank 争用和整机推理。精度与周期解耦，既无 RTL 仿真，也无实际工艺面积或能耗测量。高共享度点以单组服务为基础，不能直接作为真实负载权重。

## 17. 候选架构决策

- **统一 PU**　保留固定树、单路 FP32 末端累加和 Temporal 的 Head 轮转。MHA 走 T1，GQA 和 MQA 按共享度、带宽与反馈选择 R。F1 在统一硬件上对应 T1 的执行顺序。优先不增加分段出口或 Hybrid。
- **Lane 和上下文**　默认 {h['lanes']} Lane、最大 R=4。每个 Head 保留四个点积槽，合计 {t.acc_contexts} 个 FP32 累加上下文。R=8 作为极窄接口扩展。若存储或工作负载条件改变，重新核对候选。
- **Buffer**　保留两字锁存和双页，Query {t.query_bits//8:,} B、Weight {t.weight_bits//8:,} B，含预装页。RF 各一条 32 B/周期读和装入通路。Temporal 可尝试单 Bank 1R1W 累加和结果每向 4 B/周期。在 {len(compact)} 项 [精简端口对照](raw/candidate_check.csv) 中，相对默认端口的最大周期变化为 {delta:.2%}。跨阶段并发尚未验证。
- **选择规则**　速度最优值单独记录。允许在最短周期的 {v['compare_tolerance']:.0%} 内选择更低 R，随后优先固定或时间复用。符号效率按九组成本分别比较，共 {int(select.uncertain.sum())}/{len(select)} 格的效率赢家随成本改变。星号表示不同假设下的选型分歧。图中 T8 为扩展点，若仅实现四 Head 则在该区回退到 T4。""")
    add("下表取默认反馈延迟，列出按带宽选择的执行模式。以四 Head 为硬件上限时，MHA 始终单 Head，GQA 与 MQA 在 8 B/周期使用至多 T4，在 16 B/周期优先 T2。32 B/周期且反馈不超过 4 时可用 T1，反馈为 5 时有共享则优先 T2。")
    modes = select[select.feedback==h['feedback']].pivot(index='g',columns='bw',values='recommended')
    modes.columns = [f'{b} B/周期' for b in modes.columns]
    table(modes.reset_index())
    fig('fig12_selection','图 12　执行模式与成本不确定性')
    add("""## 18. 后续准备与复现

ATT-EXP-01 已提供校准门槛、事件追踪、资源账本及选型输入。可供后续评估复用的接口包括物理字请求、Score 写回、部分结果和输出页释放。未启动 ATT-EXP-02。候选结论仍需后续独立验证。

在工程根目录执行 `.venv/bin/python -B -m att_dram.experiments.run_att_exp_01`。每次新建 UTC 批次。原始 CSV 位于 [raw](raw/)，前后 SHA-256 核对见 [冻结区审计](frozen_audit.json)。若发现变化、约束冲突或数值回归失败，运行程序不会生成通过的 manifest。""")
    (root/'ATT-EXP-01_report.md').write_text('\n'.join(lines))
