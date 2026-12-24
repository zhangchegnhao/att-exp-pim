"""A decision memo and full record derived from CSVs, with separate evidence levels."""
import pandas as pd


def report(root,spec,counts):
    v,m,h=spec['matrix'],spec['memory'],spec['pu']
    def read(key):
        return pd.read_csv(root/'raw'/(key+'.csv'))
    def wide(df,x,y,metric):
        return df.pivot(index=x,columns=y,values=metric).reset_index()
    lines=[]
    def add(x):
        lines.append(x.strip()+'\n')
    def table(df,cols=None):
        if cols:
            df=df[cols.split()]
        def fmt(x):
            if pd.isna(x):
                return '—'
            if isinstance(x,float):
                return f'{x:,.0f}' if x.is_integer() else f'{x:.5g}'
            return str(x)
        add('| '+' | '.join(map(str,df.columns))+' |\n'+'|---'*len(df.columns)+'|\n'+'\n'.join(
            '| '+' | '.join(map(fmt,row))+' |' for row in df.itertuples(index=False,name=None)))
    def fig(k,title):
        p=next((root/'figures').glob('fig'+k+'*.png')).stem
        add(f'![{title}](figures/{p}.png)\n\n[{title} · SVG](figures/{p}.svg)　[配套数据](figures/{p}.csv)')
    base=read('layout_performance')
    by=base.set_index('layout')
    cal=read('dram_calibration')
    unit=read('joint_calibration').iloc[0]
    num=read('functional_regression')
    seq=read('sequence_length_sensitivity')
    all_iso=read('iso_lifecycle')
    iso=all_iso[all_iso.g==v['group']]
    costs=wide(iso,['initial','steps'],'layout','total')
    wins=iso.loc[iso.groupby(['initial','steps']).total.idxmin()].layout.value_counts()
    selection=read('layout_selection')
    main=wins.idxmax()
    top=base.loc[base.cycles.idxmin()]
    long=seq[seq.length==max(v['lengths'])]
    e4=read('gather_budget_length')
    e4long=e4.loc[e4.length.idxmax()]
    e4block=e4[e4.length==h['block']].iloc[0]
    length=long.set_index('layout')
    mode=read('temporal_mode_selection')
    emode=read('gather_budget_modes')
    dyn=read('dynamic_append')
    ab=read('amortization')
    sweep=read('mac_tile_codesign')
    block=read('compute_block_sensitivity').set_index('block')
    st=read('multistream_buffer')
    pair=costs[costs.initial==max(v['initial'])].iloc[-1]
    add(f"""# ATT-EXP-02　KV Cache 布局与存储访问评估

**选型结论**　以 GQA-4、4 KiB 局部数据预算为主决策场景。四种起始长度和三种生成长度等权计票，{main} 在 {int(wins.max())}/{len(costs)} 个点耗时最短。建议把它作为这一工作负载的首选，保留 D 的 16 Token 转置路径作对照。固定预算下最重的样本从 {int(pair.initial)} 个 Token 开始生成 {int(pair.steps)} 个，E 用 {int(pair.E):,} 周期，D 用 {int(pair.D):,} 周期。两者差距为 D 周期的 {abs(pair.E-pair.D)/pair.D:.2%}。短生成与长序列分别看待。

**证据边界**　下文时间为受控 BG 内顺序调度各局部块的模拟 PU 周期，包含指定的存储和追加事件。静态吞吐上限、功能精度、DRAM 命令合法性、联合周期和符号资源分别列出。没有实际 HBM3 测量、RTL 综合面积、真实功耗或 TPOT 数据。

## 1. 背景与目标

研究在同一 Temporal PU 上，Token 行、完整列、整块转置和小 Tile 转置如何改变行局部性、有效带宽、尾部开销和追加一致性。比较预填充只读、因果 Decode、同数据缓冲上限和多流压力，避免按单次读字量作决定。

## 2. 复用与冻结

基线为 {spec['previous'][0]} 和 {spec['previous'][1]}。先读 manifest 并校验两阶段源码、CSV、Trace 和既有产物哈希。功能路径沿用旧输入生成器、KVCache、QK/PV、BG 指数权重及 Golden Reference。周期路径直接使用阶段 01 的 Phase、Latch 槽释放、端口、点积轮转、反馈与写回。关闭新增约束后重新执行 GQA-4 七个基准点。

[功能回归表](raw/functional_regression.csv) 共 {len(num):,} 行，逐元素对 FP64 最大绝对误差 {num.max_abs.max():.4g}，失败 {int((~num.passed).sum())} 行。按上阶段种子重建 MHA/GQA/MQA 各自首个 KV 组的原始前缀。每次追加 1–65 都检查实际地址写入、旁路、回读和输出，十个指定长度另比 T1/T2/T4。32 Token 点另用原 PU 发射计划回放。这里未逐条执行性能扫描的浮点运算。""")
    table(read('pu_regression'),'mode macs useful_kv_bytes kv_words transferred_kv_bytes qk_cycles pv_cycles total_cycles')
    add(f"""## 3. Temporal PU 候选

16 条 FP16 Lane、固定树、FP32 单末端累加，每 Head 四个点积槽。默认 T4、双 32 B 锁存、双页 Q/Weight 共 2,048/512 B。d=128，B=32，FP16 权重，500 MHz 仅作时钟域换算。默认局部链路上限 {m['link']} B/PU 周期，扫描 {v['links']}。原模拟器的逻辑字带宽检查改由适配器按每拍最多一个锁存字配置，联合模型的传输拍另由 DRAM 链路约束。这避免把旁路和局部转置重复记成阵列传输。阶段 01 原代码不变。

## 4. DRAM 时序与校准

受控单 BG，命令按 tCK 发射，内部通路按 ps 预订，返回时间向上对齐至 PU 时钟。每个物理 burst 触发一次 RD 或 WR，先做 PRE/ACT 前置判定。行开关约束包括 RCD、RAS、RC、RP、RTP、WR、RRD 和四激活窗口。列间隔、读写方向切换、队列信用及共享链路分别约束。RD 返回采用 CL+BL，WR 采用 CWL+BL，再串行占用假设的内部链路。刷新到期后逐 Bank 预充，在受测 PCH 发 REFab 并阻塞至 RFC 完成。空闲期在下一次访问前补处理到期刷新。

队列最多 {m['queue']} 项，在途上限 {m['outstanding']}。独立请求在有限窗口中按行、FIFO 或方向排序，多 Bank 可提前激活。每次行切换和数据回传都有明确事件。旧 Phase 产生逻辑字顺序，替换的供数接口按依赖生成实际 burst，等待前一窗口 FIFO 信用或可重用的 Gather 页。就绪事件与 PU 的下一次释放共同决定后续发射。计算和内存跨度可能重叠，联合时间只取实际完成边界。未对全局队列做无限前瞻。

微基准和联合样例分别向独立进程中的 Ramulator IDRAM 回放 {int(cal.idram_accepted.sum()):,} 和 {int(unit.idram_accepted):,} 条命令，使用工程内的地址 Mapper，逐条调用 check_ready，列及刷新还核对前置命令。时间原点整体平移一拍。该核对验证已排定命令是否合法，未证明控制器或本地回传模型与商业器件等价。""")
    table(cal,'test link requests ACT PRE RD WR REFab hit_rate sustained_bw idram_accepted')
    add("""交替行样例的 ACT 可超过请求数。刷新可能发生在 ACT 与 RD 之间，导致同一行重新激活。校准检查零命中和逐条命令合法性。开发中发现旧接口固定 8 B 限制会误拒绝本地旁路，已分开检查逻辑锁存带宽与物理 beat。另检查了 Gather 提取在 FIFO 无信用时必须延后。详见 [约束测试](unittest.txt)。

## 5. 参数依据与假设

工程只读来源为 configs/expert_dram.yaml、third_party/attacc_simulator/ramulator2/attacc_bank.yaml、src/dram/impl/HBM3-PIM.cpp 和 src/addr_mapper/impl/hbm3_pim_linear_mappers.cpp。AttAcc 修改版 Ramulator 2.0，HBM3_8Gb_2R、HBM3_5.2Gbps。源码注释说明部分时序估自 HBM2。已有 Exp-DRAM 使用普通 RD 及本地返回代理。本次直接查询同一设备库，独立运行校验器，未调用 Expert 实验。

|字段|本次取值与来源|
|---|---|
|组织|运行时 16 Channel × 2 PCH × 2 Rank × 4 BG × 4 Bank × 16,384 Row × 32 Column|
|容量|由地址空间计算每 Bank 16 MiB，每 Stack 16 GiB。按源码 2R 对应 8-Hi 解释，平均每 Die 2 GiB，仅为均分推导|
|粒度|模型 DQ=32，预取 8，Column 32 B，Row 1,024 B，模型 BL=2 个 tCK。代码有 QDR 等效处理|
|ACG|逻辑四 Bank 对应一个物理模型 BG，每个 Rank 四 BG，每 PCH 两 Rank。器件未提供 Die ID，导出 die_proxy 只用于显示|
|局部链路|独立假设，非外部 DQ 换算。未引入 MACAB 等全 Bank 命令，用普通列命令加内部传输事件建模|
|探索值|其他 Row、Burst、Word 及端口均为受控变体，未按真实 SKU 标定|

运行时 tCK 与各 n 参数如下。除 tCK_ps 外单位均为 DRAM 时钟，未将这些值当作 PU 周期。""")
    add('　'.join(f'{k}={value}' for k,value in m.items() if k.startswith('n') or k=='tCK_ps'))
    add("""## 6. 五种布局

|标记|K / V 与执行方式|默认额外数据存储|
|---|---|---|
|A|两者 Token-major，PV 每页提取一条窄 Feature 窗口，合法重排和复用|双页总 1 KiB|
|B|K 行，V 按单 Bank 预留上限完整列式，默认直接写|按局部长度向上取 256 的倍数，单列可跨行|
|C|K 行，V 整块转置，PV 按完整 Block 点积|32 Token VTB 8 KiB|
|D|K 行，V 分 Tile 转置，跨 Tile 写回和读出部分结果|16 Token VTB 4 KiB|
|E|两者 Token-major，按较大页提前以行顺序收集，在线转置后送原点积 PU|默认双页总 8 KiB，另限为 2/4 KiB|

A 与 E 共用有限双页收集实现，差别在可提前重排的窗口。Gather 每页按逻辑字槽位限制容量。物理 burst 的多余元素在写端丢弃，仍计入链路和端口服务量。每次插入、转出按局部 1R1W、每方向 32 B/拍计时，另计访问延迟。B 不提供无限增长，超过预留抛出容量错误，扩容需重新分配并迁移，本次未模拟迁移。C/D 可按槽递增分配，未满页由有效位屏蔽。跨块物理 Tile 不跨 Bank 拼接，T>B 时同一 Bank 的后续局部块接续该 Tile，计算仍止于块边界。

## 7. 地址映射

全局 Token 先按 Block 轮转四 Bank，局部 t 为该 Bank 的槽号乘 B 加块内索引。K 与行式 V 的相对字节偏移为 2(td+f)。转置 V 偏移为 ⌊t/T⌋×stride + f×pitch + 2(t mod T)。B 使用预留列长替换 T。K、V 各自使用每 Bank 地址空间的一半，容量表记录实际分配页和预留。分配量子为 256 B。地址高位依次为 Channel、PCH、Rank、BG 和 Bank。Stack 固定 0，Die 代理按 Rank 和 Channel 派生，不独立参与寻址。
""")
    fig('01','图 1　物理地址')
    add("""## 8. 只读布局对比

相同 GQA-4 预填充块。qk_memory_span 和 pv_memory_span 为阶段起点至最后一笔接口传输的跨度，不与计算周期相加。""")
    table(base,'layout qk_memory_span qk_cycles pv_memory_span pv_cycles cycles utilization speedup_A speedup_B speedup_C')
    add(f"""默认预算各异时 {top.layout} 最快，共 {int(top.cycles):,} 周期。E 改用 4 KiB 后为 {int(e4block.cycles):,} 周期。在 4 KiB 时 E 的 QK 和 PV 分别为 {int(e4block.qk_cycles):,} 和 {int(e4block.pv_cycles):,} 周期，二者的消费速率为 {e4block.qk_bw:.3f} 和 {e4block.pv_bw:.3f} B/拍，PU 利用率为 {e4block.utilization:.2%}。相对更大的页，较小的页可更早交给 PU，但会限制行重排。A/E 的行调度使用预先知道的有限收集页，地址生成顺序和额外资源均计入比较。布局收益需再看动态追加和同预算结果。""")
    fig('02','图 2　相同 PU 读取')
    add("""## 9. 命令与物理搬运

下表仅静态读取，图 3 另含预填充、追加及收尾写回。physical_reads 为物理列读取，logical_words 为 PU 请求，重复扫描按实际的 Head 批次与调度计算。""")
    table(base,'layout ACT PRE RD WR REFab logical_words transferred gather_writes gather_reads partial_traffic')
    fig('03','图 3　混合访问命令')
    add("""## 10. 行缓冲与对齐

hit、miss、conflict 互斥，分别表示目标行已打开、Bank 已关闭、需要切换行。crossings 按各 Bank 连续列访问的行号变化计。busy_ticks 统计模型内激活到列就绪、列占用、预充和刷新阻塞区间并集的 Bank 拍之和，不等于整个 BG 的墙钟时间。""")
    table(base,'layout hit miss conflict hit_rate crossings bank_busy_cycles')
    timing=read('timing_policy').query("layout=='D'")
    table(timing,'page refresh arbitration cycles ACT PRE REFab')
    align=read('row_alignment_sensitivity')
    table(align[(align.row_size==m['row'])&align.tile.isin([8,16])],'tile alignment ACT crossings read_amp storage_efficiency cycles')
    add("packed 允许同字复用，word 按逻辑字向上对齐，row 使转置 Tile 起始行对齐，cross 将 V 基址移一个 burst 以允许跨行。页内填充和对齐空隙均计入分配。该压力组 d=130，另有 [字和物理 burst 扫描](raw/granularity_sensitivity.csv)。")
    fig('04','图 4　命中与行冲突')
    fig('05','图 5　观测带宽与利用率')
    add(f"""## 11. MAC、Tile 与 Block 联合扫描

共 {len(sweep)} 组，固定接口和同比扩展各一半。扩展时同步改变 PU 物理字、链路、局部端口和 RF，DRAM burst 仍为 32 B。下表取 B=128，固定 128 个有效 Token。""")
    table(wide(sweep[sweep.block==128],['scaled','lanes'],'tile','cycles'))
    table(read('tile_size_sensitivity'),'tile compute_tile cycles pv_cycles pv_lane_util partial_traffic ACT vtb_bytes')
    table(block.reset_index(),'block cycles system_context score_bytes weight_bytes partial_traffic')
    add(f"""理论上完整独立 Tile 的 PV 发射上限为 T/(⌈T/M⌉M)，实际看 pv_lane_util，T>B 时以局部计算段为准。32 Lane 配大 Tile 能缓解 PV 空槽，但固定接口下在 B=128 仍未超过 16 Lane 的最优点。64 Lane 有局部收益，需更宽计算阵列及更大 Tile，不能仅凭总周期定型。B=128 相比 32 在 D 的 128 Token 样例减少 {1-block.loc[128,'cycles']/block.loc[32,'cycles']:.2%} 周期，系统上下文由 {int(block.loc[32,'system_context']):,} 增至 {int(block.loc[128,'system_context']):,} B。暂保留 B=32。""")
    es=read('gather_codesign')
    ebest=es.loc[es.groupby(['block','lanes']).cycles.idxmin()]
    add("对 E 单独固定 4 KiB 和相同接口，扫描不超过 B 的读取分段。下表为每种 B 和 Lane 数的最快组合。compute_tile 表示收集跨度，存储始终按 Token 连续。")
    table(ebest,'block lanes compute_tile cycles pv_lane_util system_context')
    add("E 在 128 Token 的四档 B 中均以 16 Lane、16 Token 读取段最快。B=64 的只读收益值得保留复核。B=32 与已有功能及周期模型的块边界一致，先以较小上下文衔接后续评估。这里不据此宣称 B=32 达到吞吐最优。")
    for k,label in [('06_cycles','总周期'),('06_lanes','PV 有效 Lane'),('06_stall','取数等待'),('07','Block 扫描')]:
        fig(k,'联合设计　'+label)
    add("""## 12. 动态追加与可见性

每步先提交 K，新 V 直接掩码写入或放入带标签 VTB，随后只读有效前缀。未满页的最新值从局部端口旁路。满页完成转置后进入写队列，与 QK 历史读仲裁，在 PV 前设置可见性屏障。下表取初始 31、生成 16，均值与分位数按单次可见成本计算。flush_avg 包括转置到最后一拍写回，和读有重叠，不另加到总周期。最后不足 Tile 在 drain 时写回。""")
    table(dyn[dyn.initial==31],'layout strategy ordinary_avg append_mean append_p95 append_p99 flush_avg bypass_bytes total')
    table(read('mixed_arbitration'),'layout arbitration total mixed_bw turnarounds conflict')
    add("mixed_bw 只统计首个新增 Token 至最后一步读取完成的读写量和周期。预填充与结束排空分别给出 prefill_wr 和 drain_wr_bytes。满页发出写请求后，在 PV 屏障前保留写回源页，该段没有新的追加。")
    add("按读优先、写优先、FIFO 和行感知比较。相同访问序列下不同布局可能适合不同策略。每 Token 显式记录见 [Decode 步骤](raw/decode_steps.csv)，预填充 K/V 布局成本在 total 中。")
    fig('08','图 8　追加可见延迟')
    add("""## 13. VTB 容量与端口

单流完整页为 2Td B。小页按 Token 切分，Feature 子块决定串行转置与写请求分组，所有 Feature 的局部状态一起计费。T=64 且 B=32 时要等四 Bank 轮转后同一 Bank 的下一个局部块，特意延长生成直到首个完整 Tile 写回。下表 vtb_bytes 含可能同时存在的四个局部页。""")
    table(read('tile_append'),'tile steps vtb_bytes flush_count append_mean flush_avg final_drain')
    table(read('transpose_buffer_sensitivity'),'sub features vtb_bytes subflushes transpose_cycles write_amp total')
    add("""## 14. 多流和置换

按 Request、Layer、KV Head、物理 Bank、Tile 和子块标记流，按 LRU 置换。单独模拟 V 追加与最新向量旁路探测，不含整个历史前缀读取。溢出只写脏元素，重访时读取旧元素再续写。双缓冲提供两组可用页。该测试不假定完全隐藏回写。各流轮转起始 Bank，BG 共享增加配置中的访问等待。下面比较八流、单份、16 Token 页。""")
    table(st[(st.streams==8)&(st.copies==1)&(st['sub']==16)],'scope slots vtb_bytes spills reloads spill_bytes reload_bytes cycles_per_vector')
    add("同为 32 KiB 时，每 Bank 两槽与共享八槽都能容纳该八流样例。共享池在分布倾斜时可能有价值，本次均衡轮转没有证明它一定更优。若使用 D，可按每个同时驻留的未满流分配一个 4 KiB 页，按实际流数扩容。只在槽不足时启用 LRU 与写回重装。")
    fig('10','图 10　多流压力')
    add("""## 15. 读写放大和序列长度

有效读需求按 KV 复用后计，包含由 VTB 供应的元素。读放大为接口读取字节除以该需求，旁路可使其低于 1。写放大按预填充、追加和收尾的全部物理写字节除以对应有效 K+V 字节，同时单列 V。假设支持字节掩码，不引入未建模的 RMW。""")
    table(dyn[dyn.initial==0],'layout strategy read_amp write_amp v_write_amp v_write_requests masked_bytes vtb_bytes')
    fig('09','图 9　读写放大')
    table(long,'layout length cycles REFab ACT hit_rate utilization')
    add(f"""最长序列逐块调度全部实际请求，沿用上一块的打开行、命令期限、刷新相位和链路占用。四个 Bank 各承载 32,768 Token，K/V 合计正好 64 MiB。另测 [E 的 4 KiB 双页配置](raw/gather_budget_length.csv)，最长点为 {int(e4long.cycles):,} 周期，D 为 {int(length.loc['D','cycles']):,}。长序列图只比较预填充读取，动态实验单独保留因果顺序和 Flush。""")
    fig('11','图 11　完整访问序列')
    add("""## 16. 供数、时序与复用模式

理论满载需求为 2M/R B/周期。微基准测供给，工作负载另测消费，不能从后者反推最大可供带宽。""")
    table(cal[cal.test=='stream'],'link peak_link_bw sustained_bw REFab')
    table(base,'layout qk_bw pv_bw effective_bw stall_ratio memory operand raw buffer_read buffer_write backpressure fill drain')
    table(read('representative_pu'),'mode qk_cycles pv_cycles cycles utilization')
    add(f"""默认 D 的 T4 有效利用率为 {by.loc['D','utilization']:.2%}，阶段 01 固定供数的基准为 96.60%。在链路上限 8 B/拍时，独立流只能持续 {cal[(cal.test=='stream')&(cal.link==8)].sustained_bw.iloc[0]:.3f} B/拍。8 B/拍可以保留为理想匹配目标，后续应直接复用事件接口。下表为 E 的 4 KiB 配置，分别列出 G=4 和 8 的周期。""")
    table(wide(emode[emode.g.isin([4,8])],['g','link'],'mode','cycles'))
    xt=emode[(emode.g==8)&emode['mode'].isin(['T4','T8'])]
    add("对 E 固定 G=8，T4 扫描两次，T8 一次。下表列出 T8 在各接口的代价。若仅把每字节上下文的归一化开销记作 w，使用 cycles×(1+w×system_context) 衡量。w 上界以下才支持 T8，忽略额外逻辑时该上界偏乐观。")
    gain=[]
    for link,sub in xt.groupby('link'):
        y=sub.set_index('mode')
        a,b=y.loc['T4'],y.loc['T8']
        penalty=b.cycles*b.system_context-a.cycles*a.system_context
        gain.append(dict(link=link,T4_B=a.system_context,T8_B=b.system_context,T4_read=a.transferred,
                         T8_read=b.transferred,saving=1-b.cycles/a.cycles,
                         w_max=(a.cycles-b.cycles)/penalty if penalty>0 else None))
    table(pd.DataFrame(gain))
    fig('13','图 13　D 的复用度扫描')
    fig('15','图 15　追加和读取的联合时间线')
    add("""## 17. 读取收益、追加与摊销

总成本按时间线取预填充、逐步可见等待、与刷新和写回重叠的读取、最终排空之和。下表均为 GQA-4，限制额外数据缓冲为 4 KiB。A 使用 1 KiB，E 总计 4 KiB，B/C 最多只转置 16 Token，D 使用一整页。另有 [不同 G 与默认预算](raw/amortization.csv) 和 [同预算原表](raw/iso_lifecycle.csv)。""")
    table(costs)
    add("只报告采样区间。若 D 相对 E 从慢转快或反向变化，两次实测点之间才可能有交点，不能把离散步数当作精确临界值。")
    for initial,sub in costs.groupby('initial'):
        gaps=(sub.D-sub.E).tolist()
        steps=sub.steps.tolist()
        flips=[f'{a}–{b}' for a,b,x,y in zip(steps,steps[1:],gaps,gaps[1:]) if x*y<=0]
        add(f"- 起始 {initial}，D 减 E 为 {gaps} 周期。"+('符号变化区间为 '+', '.join(flips)+' 个生成 Token。' if flips else '未观察到交叉。'))
    add("固定 4 KiB 上限，按共享度观察各点最快次数。第二表限定初始 128、连续生成 16。G=8 分两轮 T4，读开销因重扫而增加，不能把不同共享比的执行时间直接当作同一工作量。")
    fastest=all_iso.loc[all_iso.groupby(['g','initial','steps']).total.idxmin()]
    table(pd.crosstab(fastest.g,fastest.layout).reindex(columns=list("ABCDE"),fill_value=0).reset_index())
    table(wide(all_iso[(all_iso.initial==128)&(all_iso.steps==16)],'g','layout','total'))
    add("整块 C 与小 Tile D 在同预算表中均可按 16 Token 写回。两者主要区别在读取顺序和部分输出。整块一次转置的 8 KiB 版本及其他未限预算配置见默认预算表。")
    fig('12','图 12　同预算生命周期开销')
    add("""## 18. 资源与容量

K/V 逻辑字节与实际页分配相除得到存储效率。整列预留、Tile 尾部、对齐及页内碎片归入 DRAM 容量开销。VTB、读时 Gather、Latch、系统上下文和跨 Tile 输出分列，部分输出原位复用已有页。""")
    table(read('hardware_resource_count'),'layout vtb_bytes gather_bytes metadata latch_bytes partial_capacity system_context mapping_bytes valid_bytes local_ports transpose_mux_bits')
    table(base,'layout logical_bytes allocated_bytes overhead storage_efficiency')
    add(f"""[成本敏感性](raw/cost_sensitivity.csv) 按公共 PU 归一为 1，加上局部数据、标签、映射表与有效位的总字节乘 {v['storage_weights']}，另加选择器 bit×{v['mux_weight']}、本地端口×{v['port_weight']}。以总周期乘成本作敏感性排序。地址类型和原控制状态另列，未标定额外地址生成器门数。数据预算不含元数据。没有工艺依据，未折算 mm²、pJ 或实际 DRAM 容量损失。""")
    fig('14','图 14　存储效率')
    add("""## 19. MHA、GQA、MQA

单 KV 组有 G 个 Query。MHA 按 Head 独立存储。GQA 保持同一个 KV 在局部共享。MQA 只有一份 KV，超过 R 时重扫。完整形状对照固定 Hq=64，d=128 和 32 Token，下表为 D 在默认链路的局部工作周期之和，未假设同时完成或模拟全局映射。""")
    table(wide(read('aggregate_work').query("layout=='D'"),['attention','g','kv_heads'],'mode','bank_work'))
    add("""## 20. 当前架构推荐

选择图采用预填充后生成两步，按相同局部数据预算比较 A–E。允许在最快点 2% 内优先更小的数据存储，星号表示近似并列或符号成本改变赢家。""")
    table(selection.groupby(['budget','selected']).size().rename('points').reset_index())
    add(f"""共 {len(selection)} 格，{int(selection.uncertain.sum())} 格有上述不确定性。以下为候选决策，按 4 KiB 生命周期样本等权，不能解释为生产负载占比。

|决策|候选与证据|状态|
|---|---|---|
|布局|{main} 为默认预算下优先项。保留 D 评估高复用历史读取，完整列 B 的预留与 Scatter 较重|有条件支持|
|B / T|B=32。E 的读取收集按 16 Token 段，D 的 V 存储 Tile 为 16。两种含义不同|系统流水待测|
|计算|16 Lane、单末端 Temporal，维持四个点积槽。宽阵列需配套增宽供数|保留候选|
|VTB|E 不配写入 VTB，使用 2×2 KiB 读转置页。D 以每活动流一份 4 KiB Bank-local 页为起点，双份与 BG 池按压力启用|待多流负载验证|
|模式|MHA T1，G=2 用 T2，G≥4 用 T4。G≥8 且持续供数不足时保留 T8 扩展，需承担加倍上下文|不默认扩至八 Head|
|供数|沿用阵列、局部链路和锁存联合模型，分开记录 QK 与 PV。不统一替换为常数 8|建议保留|
|精简项|暂不增加独立向量累加阵列、固定全列预留或常开双份 VTB|本阶段未定型|""")
    fig('16','图 16　受预算约束的选择图')
    add("""## 21. 局限与适用条件

- 模型只覆盖同一受控 BG，块间保留 DRAM 状态，PU 阶段排空后串行切换。多 Bank 校准包含提前激活，读取矩阵未实现跨 Bank PU 并发或全局寻优。带宽受预取窗口与调度影响。
- Ramulator 交叉验证覆盖基准命令和代表性联合 Trace。非默认粒度是设计空间变体。内部通路、掩码写、地址生成代价、页端口和刷新调度策略均需进一步标定。
- 多流压力按轮转到达与明确的 LRU 规则测量。双份代表额外驻留页，未假定异步写回免费。单流摊销未混入其他流的溢出。1、4、16 个生成 Token 的采样不能支持普适的临界长度或尾延迟承诺。
- 没有实测器件、综合工艺或已校准能耗模型。未引入 MLA、Expert 计算、完整 Softmax、SMU 或系统推理性能。

## 22. 后续准备与复现

已提供物理地址、逐请求 DRAM Trace、PU 事件、追加时序和返回接口。下一阶段可用这些事件重放局部供数。尚未启动 ATT-EXP-03，也未冻结布局或硬件参数。

在工程根目录运行 `.venv/bin/python -B -m att_dram.experiments.run_att_exp_02`。详见 [运行记录](manifest.json)、[冻结核验](frozen_audit.json)、[有效配置](resolved_config.json)、[原始数据](raw/) 和 [时序记录](traces/)。""")
    (root/'ATT-EXP-02_report.md').write_text('\n'.join(lines))
