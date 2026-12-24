"""Decision report generated from the batch CSVs."""
import pandas as pd


def report(s,d,counts):
    lines=[]
    def read(key):
        return pd.read_csv(d/'raw'/(key+'.csv'))
    def add(txt):
        lines.append(txt.strip()+'\n')
    def table(df,fields=None):
        if fields:
            df=df[fields.split()]
        def fmt(v):
            if pd.isna(v):
                return '—'
            if isinstance(v,float):
                return f'{v:,.0f}' if v.is_integer() else f'{v:.5g}'
            return str(v)
        add('| '+' | '.join(map(str,df.columns))+' |\n'+'|---'*len(df.columns)+'|\n'+'\n'.join(
            '| '+' | '.join(map(fmt,row))+' |' for row in df.itertuples(index=False,name=None)))
    def pivot(z,x,y,k='acg'):
        return z.pivot(index=x,columns=y,values=k).reset_index()
    def fig(i,caption):
        p=next((d/'figures').glob(f'fig{i:02}_*.png')).stem
        add(f'![图 {i}　{caption}](figures/{p}.png)\n\n[图 {i}　{caption} · SVG](figures/{p}.svg)　[数据](figures/{p}.csv)')
    core=read('architecture_comparison')
    a=core.set_index('arch')
    v=s['matrix']
    cal=read('calibration')
    val=read('functional_regression')
    can=read('candidate_validation')
    profiles=can[can.axis.isin(['matched','balanced','compact'])]
    chosen=profiles.query("arch=='A' and layout=='D' and length==1024 and axis=='balanced'").iloc[0]
    other=profiles.query("arch=='D' and layout=='D' and length==1024 and axis=='balanced'").iloc[0]
    z=read('layout_pipeline_comparison')
    sel=read('architecture_selection')
    add(f"""# ATT-EXP-03　独立 SMU 与四阶段 Attention 流水线评估

**建议**　对单流、历史读占主导的 GQA-4，优先验证架构 A 与布局 D 的组合。每 Bank 保留 2 条 FP32 FMA，Merge 与 QK/PV 共用发射权限，采用单 Block Context。若项目优先追求静态吞吐，可保留架构 D 双 Context 作为备选。两处字母 D 分别指独立 SMU 交错架构和分 Tile 转置存储。

**依据**　在 1,024 Token、提前计算 Gamma、4 项队列的同参数复测中，A 配布局 D 用 {chosen.acg:,} 周期，D 配布局 D 用 {other.acg:,} 周期。独立交错少用 {1-other.acg/chosen.acg:.2%} 周期，Bank 内存储从 {chosen.bank_bytes:,} 增至 {other.bank_bytes:,} B。固定负载下这项收益不足以支持默认增加并发硬件。短生成和多流另看第 18–19 节。

**范围**　只计一个 ACG 内从本地调度到各 Bank Running State 就绪的周期。动态表另有预填充、追加与终末写回。下文全部为功能验证、时序模拟或参数化分析，未测量 HBM3、RTL、实际面积、功耗、整层延迟或 TPOT。

## 1. 研究问题

固定四 Bank、每 Bank 一套 16 Lane Temporal PU，分离独立 Merge、跨块交错、Softmax 共享、供数争用的效果。主消融从上一阶段建议的布局 E 出发，再用布局 D 和实际追加路径复核。主矩阵含 {counts['pipeline_performance']} 个不同输入配置。联合候选和单变量复测单列，重复的对照点不作为独立样本计票。

## 2. 前期复用与冻结

运行时逐项核验 {', '.join(s['previous'])} 的历史源码与产物。00 提供 FP64 参考、FP16 输入、局部权重、两种状态合并和归一化。01 提供原始打分板、发射顺序、端口与反馈。02 提供物理映射、带标签 VTB、DRAM 控制器和 IDRAM 校验器。03 新增适配器，将单次长请求拆成可交错的命令窗口。早期的 02 批次也纳入冻结哈希。00 的批次保存了汇总 CSV，未另存逐拍 Trace。

## 3. ACG 微架构

一个控制器维护四个 Bank、共享队列、命令期限与刷新。各 Bank 单独持有 Query、Score、Weight、局部输出、Running State、锁存与 Gather 或 VTB。一项工作为一个 Request、一个 KV 组内至多 R 个 Head 与一个 Block。Token 按块轮转，组内 Head 超过 R 时完成当前批次后重扫。表内 work 统计 Block 与 Head 批次组合，requests 统计逐 Head 的 Softmax。

## 4. 共享 Softmax

分数按 1/√128 缩放。缩放并入发射结果路径，未增加独立阶段。MAX → SUB → EXP → FP16 转换 → SUM 各自有有限吞吐与延迟。采用整行完成后进入下一算术阶段，不同行可流水。SUM 按 00 的默认行为使用舍入后的权重。返回未归一化 Weight 与两个 FP32 标量。EXP 数值调用精确函数，时序参数独立配置，没有 LUT 性能标定。

每个在途槽保留一行输入、权重、标量及 Tag 直到返回完成。队列满时等待项留在源 Context，由有界页面限制总量。RR、FIFO、PV 就绪优先和占用压力优先均只看已到达请求。按块、按 Head 和分 8 个 Score 传输三种方式均等待整行到齐再做 MAX。流式传输占用同一槽，不推测未来最大值。小包按实际拍数对齐。

## 5. Bank-local SMU

先读当前与前驱的 m，比较后计算 γ=exp(−|mₐ−mᵦ|)。高值状态加 γ 乘低值状态，标量 l 与 128 维 o 共用 FMA。每 Head 第一个有效块复制 520 B 并设置状态有效位。其余块各需 129 次 FP32 FMA，读、写状态和块输出有单独期限。状态带版本，只有前驱已提交、当前标量可用时才允许提前 Gamma。每 Bank 同时至多一个 Gamma 请求。

## 6. Shared Merge 强基线

A/B 和 C/D 使用相同 FP32 FMA 数量、相同状态精度与端口模型。A/B 在状态复制或 FMA 服务区间独占 PU 发射，比较和 EXP 准备仍可与 PU 重叠。共享路径可优先处理就绪 Merge。原 FP16 乘法器不具备 FP32 乘法精度，树加法器也没有可直接复用的融合路径，因此未假定免费共享 FP32 乘法。另付费测试了 8/16 Lane 与 64 B 状态端口。

## 7. 精度和约束

每条 FP32 FMA Lane 每拍至多发射一次。有效并行度受状态宽度除以 4 限制。首块复制和普通合并分别计数。全 Mask 保留空状态，功能路径绕过无效指数差。性能工作负载只有有效前缀和尾块，未将任意稀疏 Mask 当作已验证的性能优化。

## 8. 调度和依赖

A/C 每 Bank 当前块提交完毕后才启动下一块。B/D 允许交错，固定方案按 QK₀、QK₁、PV₀、PV₁ 成对推进，就绪方案优先可执行 PV，另测优先填满 Context。QK 与 PV 在同一 Bank 内互斥。Head 输出在原 PU 最后一个有效特征写回时到达，各 Head 可按自己的版本启动 Merge。同步方案按阶段设屏障，已经没有 PU 工作的 Bank 退出屏障。异步方案各自推进。

## 9. 多 Bank 联合时钟

命令采用 02 的 Ramulator HBM3-PIM 参数，tCK 为 {s['memory']['tCK_ps']} ps，PU 候选时钟 500 MHz。每次仲裁最多 {s['default']['quantum']} 个 Burst，按请求到达事件锁定该窗口，其后重新竞争。保留 16 项在途限制、行局部调度、ACT/PRE、读写轮转、共享列时序和刷新。候选链路上限 16 B/PU 拍。bank 变体仅分离返回资源，命令与 CAS 仍共享。控制器按窗口预订，未实现跨窗口全局最优重排。""")
    table(pivot(read('dram_supply_sensitivity'),['scope','link'],'arch'))
    table(pivot(read('quantum_sensitivity'),['layout','quantum'],'arch'))
    add("""## 10. Context 页面

每个 Head 的单份 Query 256 B、运行状态 520 B。每个 32 Token 临时页含 Score 128 B、Weight 64 B、标量 8 B、输出 512 B。四 Head 双页逻辑合计 8,800 B。物理账本增加第二份 Query、点积槽、队列、锁存与控制等。Weight RF 和跨 Tile 部分输出原位复用。每个 Stream 的状态单独计费，批次结束后 Running State 移交给后续接口，此处不模拟跨 Bank 传输。

页面按分配、生产、就绪、消费、释放和空闲推进。分块传输或 Head 先行消费时，整页状态表示整体里程碑，逐 Head 和分段依赖见 SCORE_READY 与 OUTPUT_READY。最后一次接收完成才释放 Score，PV 完成才释放 Weight，最后一次提交后释放输出。槽位保守保留至整项工作结束。单输出口实验对 PV 与 SMU 采用阶段互斥，双端口允许不同有效数据并行读写。""")
    table(read('context_depth_sensitivity').query('context_width==16 and output_ports==2'),
          'arch contexts peak_context acg bank_bytes context_util context_full')
    fig(8,'Context 深度')
    add("""## 11. 理论和校准

理想一批四 Bank 的稳态 II 不小于 PU、Softmax 算术、SMU、通信和供数五项服务需求的最大值。对每 Bank 四 Head、B=32 的完整批次，PU 理想发射下界 2,048 拍，共享 16 B 链路读 65,536 B 下界 4,096 拍。半双工 128 bit 总线按有效载荷 3,200 B 至少 200 拍。两条 EXP Lane 对 512 个分数至少 256 个发射拍。两条 FMA Lane 对四 Head 后续块至少 4×65 拍。不同资源可以重叠，不能用该下界代替实际完成时间。

理想校准单 Head、Q=P=256、共享 Softmax 每请求 32 拍。四请求 128 拍可放入另一块 QK 窗口。四 Bank 的 PU 均在 1,024 拍完成第二次 PV。状态复制、最后一次 Gamma 和写回仍需时间。完整校准记录如下。""")
    table(cal,'check passed macs kv_words qk_cycles pv_cycles total_cycles pu_path commands')
    add(f"""向工程内 IDRAM 独立回放 {int(cal.commands.sum()):,} 条代表命令并核对时序、前置命令。额外检查链路、SMU、PU、EXP、通信区间不重叠、队列深度、页所有权和提交版本。开发时修复了提前收集重复发起、多流同步写回重复进入延迟队列的问题。两流溢出已纳入回放。旧阶段未修改。

## 12. 功能回归

{len(val)} 个前缀、分布、共享度、精度和合并组合，失败 {int((~val.passed).sum())}，相对 FP64 最大绝对误差 {val.max_abs.max():.5g}。G=4、257 Token 使用 A/D 的实际状态提交顺序重放，其他用例按 Bank 局部顺序执行。归一化与最终汇总仅用于 Golden 验证。功能输入与性能扫描分离，未对所有长序列逐 MAC 执行浮点重算。""")
    table(val.groupby(['weight','strategy']).agg(cases=('passed','size'),max_abs=('max_abs','max'),failed=('failed_elements','sum')).reset_index())
    add("""## 13. 四组核心消融

布局 E、32 Token 块、1,024 Token、GQA-4、T4。四列架构的资源相同部分包含 16 Lane PU 和两条 FP32 FMA。A/C 单 Context，B/D 双 Context。qk、pv 和 smu 是四 Bank 区间之和。acg 是整个组完成时间。""")
    table(core,'arch contexts acg first steady_ii pipeline_drain qk pv smu useful pu_busy bank_bytes')
    table(read('ablation'))
    fig(1,'核心架构')
    fig(2,'并发资源区间')
    fig(3,'四 Bank 与多 Head 时间线')
    add(f"""## 14. 独立 SMU 的增量收益

在交错组，B→D 少用 {1-a.at['D','acg']/a.at['B','acg']:.2%}。A→D 的周期降幅为 {1-a.at['D','acg']/a.at['A','acg']:.2%}，负值表示耗时增加。D 将 {a.at['D','hidden_ratio']:.2%} 的 SMU 忙碌区间与本 Bank PU 预订区间重叠，其中 PU 可能也在等数。D 消除了显式的 Softmax 派发等待，memory + fill 却由 A 的 {a.at['A','memory']+a.at['A','fill']:,} 增至 {a.at['D','memory']+a.at['D','fill']:,} Bank 周期。减少的派发等待未能抵消增加的供数停顿。

每 Bank 使用互斥主原因核算。QK/PV 内部分解为发射、供数、操作数、累加、端口和排空，外部另分队列满、等待权重、状态、Context、Merge 占用、屏障及空闲。gather_wait 是 E 的 PV 供数含启动，gather_backpressure 是 FIFO 信用限制提取的额外等待。二者为诊断项。请求等待、Gamma 等待与重叠区间也不可重复相加。""")
    table(core,'arch issues memory fill soft_wait queue_stall context_full merge_blocked state_wait idle hidden exposed tail')
    fig(7,'主原因停顿')
    add("""## 15. FMA Lane 数

32 B 状态端口下最多同时输送 8 个 FP32 元素。16 Lane 的额外吞吐仅在更宽端口下有机会兑现。独立部署可用单 Lane 接近稳态，尾部和共享式占用更长。两条 Lane 作为折中。""")
    table(read('smu_lane_sensitivity').query('state_width==32'),'arch fma acg fma_cycles fma_util smu hidden exposed tail')
    fig(4,'FP32 FMA 宽度')
    add("""## 16. Softmax 与队列

soft_compute 为 MAX 启动至 SUM 完成的均值，soft_service 含源端等待和往返。soft_ii 是实到流下相邻请求启动间距，包含空闲。queue_full_wait 为源端等待的请求周期之和。增加容量可以转移等待地点。默认点未显示增设第二个 Softmax 的必要。""")
    table(read('softmax_resource_sensitivity').query('exp==2 and exp_ii==1 and reduction==4 and exp_latency==4 and scope=="bg"'),
          'queue io_pages acg soft_compute soft_service soft_ii queue_full_wait soft_busy exp_util')
    table(read('bg_bus_sensitivity'),'bus duplex acg bus_util bus_physical soft_service')
    table(read('softmax_queue_statistics').query('group==4'),'arrival arbitration acg queue_peak queue_full_wait soft_service')
    fig(5,'Softmax 资源')
    fig(6,'请求到达与占用')
    fig(14,'通信宽度')
    fig(19,'计算与等待热图')
    add("""## 17. Gamma 依赖

local 每 Bank 单独配置 EXP。shared 与 early 向 BG 发送差值并返回 γ，每方向 4 B，按总线拍对齐。shared 等输出就绪，early 在前驱已提交并收到 m 后启动。每 Bank 一项请求，额外队列已计费。提前计算可减少等待，需接受共享 EXP 的竞争。""")
    table(read('gamma_generation'),'arch gamma acg gamma_ops gamma_exp_wait soft_exp_wait gamma_stall gamma_bytes smu_wait')
    fig(12,'Gamma 生成')
    add("""## 18. 布局与动态 Decode

下表在架构 D 下比较布局 D/E，每 Bank 同为 4 KiB 数据缓冲。decode=0 表示已有历史的静态读，其余包括预填充、每次追加后读当前前缀及最终排空。静态读取时 D 避免 Gather。在 1,024 和 4,096 的起点上，生成一次时 E 的连续写入更划算，生成四次后 D 已收回成本。只定位在采样区间，不拟合单一临界长度。""")
    table(pivot(z,['length','decode'],'layout','total'))
    add('进一步采用 4 项队列和提前 Gamma，比较架构 A 与 D 的完整写入及读取。下表为相同工作量下的总周期。')
    table(pivot(read('decode_choice'),['arch','length','decode'],'layout','total'))
    fig(10,'布局与追加')
    add("""## 19. Gather、VTB 与竞争

E 预取使用真实 V 地址，按独立页进行物理读、插入、重排和提取。无预取等待上一页提取完，按需策略可填下一页，提前策略在 QK 期间发起首个空闲页，或前一 PV 结束后为已分配的后继块准备首段。缓存不足时不越过所有权边界。观察 qk 与 pv 可见早取会把压力转回共享链路。默认不额外增加 Gather 页。

D 每 Bank 默认一份 VTB，按 Request、KV、Bank、Tile 定位。单流满页在 QK 期间写回，相关 Bank 的 PV 必须等写回。多流写回为同步路径，槽位有限时按 LRU 写脏元素并重装。未满页由端口旁路。多流测试采用相同起始 Bank，故是热点压力场景。单流收益不能推广到所有多流部署。""")
    table(read('gather_buffer_sensitivity').query('gather==4096'),'pages fetch gather_ports early_pages qk pv acg gather_backpressure gather_rd gather_wr')
    table(read('vtb_pipeline_statistics').query('slots==1'),'layout streams vtb_spills vtb_reloads vtb_spill_bytes vtb_reload_bytes vtb_bypass total')
    fig(11,'读写缓存争用')
    add("""## 20. Compute Block 选择

长度固定为 1,024 Token。架构 D 配布局 D 的相同周期来自饱和控制器下相同的读请求流，块边界并未改变发射瓶颈。B=16 首块更早，但增加合并次数。B=64/128 增加上下文与首块等待，B=32 在状态流量和启动之间折中。另见 [不同长度的联合复测](raw/joint_choice.csv)。""")
    table(read('block_size_sensitivity'),'arch layout block work requests merges first acg bank_bytes')
    fig(9,'块大小')
    add("""## 21. 同步与异步

表内使用固定双块配对和轮询。fairness 按活跃 Bank 各自完成的工作数除以本地历时计算 Jain 指数，空 Bank 不参与。严重失衡时屏障等待增加，允许各 Bank 独立推进。多流按固定顺序交错，不寻找新的物理映射。""")
    table(read('bank_imbalance').query('arbitration=="rr"'),'loads sync acg barrier idle fairness')
    table(read('scheduling'),'arch schedule sync acg barrier context_full')
    table(read('multistream_pipeline').query('arbitration=="rr"'),'streams sync acg barrier queue_full_wait bank_bytes')
    fig(16,'Bank 不均衡')
    add("""## 22. MHA、GQA 和 MQA

第一表为单 KV 组 512 Token，最多 T4。MHA 对每个 Head 另存 KV，GQA 组内共享，MQA 多批重扫同一份 KV。第二表固定 64 Query Head，列出相同形状各组工作量之和。MQA 仅 G=64 满足该对照。最后一表为 256 Token 的 T4/T8 对照。T8 对高共享有明确收益，仍需额外状态与物理端口验证。""")
    table(pivot(read('attention_type_comparison'),['attention','group'],'arch'))
    table(pivot(read('layer_work'),['attention','group','kv_heads'],'arch','work'))
    table(read('temporal_mode').query('group>=8 and active>=4'),'group active acg read_bytes useful bank_bytes')
    fig(13,'共享度')
    add("最长序列亦逐请求执行。仅缓存与到达时间无关的操作数顺序，保持行、刷新、队列、页与版本状态。")
    table(pivot(read('sequence_length_sensitivity'),'length','arch'))
    fig(15,'序列长度')
    add("""## 23. 硬件账本与参数成本

下表先列每 Bank 物理字节和 BG 汇总。每 Bank 16 个 FP16 乘法器、15 个归约加法器、一个 FP32 末端累加器来自 01。新增比较器、FP32 Merge、Gamma、页面、标签和共享单元。输出页与部分结果共用。每 Bank 的 4 KiB VTB 槽与 E 的 4 KiB Gather 分别按布置计费，未按活跃 Stream 数盲目复制。""")
    table(core,'arch query_rf weight_rf scores outputs scalars running accum latch pu_queues context_tags gamma_registers gather_sram controller bank_bytes bg_bytes acg_bytes')
    table(core,'arch fp16_mul reduction_add fp32_acc fp32_fma comparator local_exp output_access exp_lanes bg_bus_bits input_buffer weight_buffer state_buffer request_buffer active_tags')
    add(f"""符号成本以四个公用 PU 为 4。每字节权重 {v['cost_bytes']}，每个独立控制器权重 {v['cost_control']}，另按 FMA、EXP、端口、互连与逻辑数量分别乘 {v['cost_fma']}、{v['cost_exp']}、{v['cost_port']}、{v['cost_width']}、{v['cost_logic']}。效率为 10⁶/(总周期×符号成本)。这只是相对权重敏感性。预算按每 Bank 全部已计存储字节判断，BG 单列。超预算标记不可行，见 [可行性表](raw/buffer_feasibility.csv)。

联合候选分 matched 原配置、compact 单 FMA 单 EXP 64 bit、balanced 双 FMA 双 EXP 128 bit。后两项均提前 Gamma，队列深度 4。以下为 1,024 Token 各成本假设下的效率最高项。""")
    costs=read('candidate_cost')
    table(costs.loc[costs.groupby(['byte','control']).efficiency.idxmax()])
    fig(17,'物理存储')
    fig(18,'符号成本')
    add("""## 24. 局限

- 采用命令窗口仲裁和共享 CAS，窗口粒度与请求时序均可能改变排序。IDRAM 回放验证代表性命令合法性，没有独立校准整个控制器吞吐。链路、端口、EXP、FMA 和 500 MHz 都是候选参数。
- PU 适配器限定 16 Lane、FP16、32 B 字、16 Token 分段。单个 Head 批次完成后释放 Running State 给外部接口，未计后续接收阻塞。Score 分段只提前传输，不执行增量 MAX。BG 总线计入有效载荷与对齐，不计物理布线延时和协议头。
- 多流按固定到达顺序，写入阶段保守串行。长序列保留完整访问状态，长历史动态追加限于 4,096 起始 Token，1,024 以上只测 1/4 步。未执行所有参数笛卡尔积。符号模型不含版图、ECC、时钟树、门级互连和真实能耗。
- 已有 00 对照覆盖数值语义，03 的部分样例按实际提交顺序重放。时序仿真跟踪数据标识和有效范围，未保存所有工作点逐元素的输出。无跨 Bank 归约性能或全局推理结论。

## 25. 最终候选

预算选择图使用原参数，比较四架构和两种布局。在最快可行点的 2% 内先选每 Bank 存储小者，再选周期少者。星号表示多个候选接近。下表使用提前 Gamma 的联合复测，避免将不同单变量最优点直接拼接。""")
    table(profiles.query('axis=="balanced" and layout=="D" and arch in ["A","D"]'),
          'arch layout length acg first bank_bytes bg_bytes hidden_ratio')
    table(sel.groupby(['budget','selected']).size().rename('points').reset_index())
    add(f"""|项目|下一轮建议|依据或待确认项|
|---|---|---|
|架构|A，共享发射，单 Context，异步 Bank|单流历史读取优先节约容量。独立交错只作吞吐备选|
|计算|16 Lane Temporal，四个点积槽，T1/T2/T4|G≥8 保留 T8 扩展，需更大物理存储|
|Merge|每 Bank 2 条 FP32 FMA，状态每拍 32 B|共享基线同样支付 FP32 资源。单 Lane 是成本备选|
|Softmax|每 BG 一个，2 EXP，MAX/SUM 宽 4，SUB 和转换各 4，双 I/O 槽|EXP 候选延迟 4，II 为 1。首块与队列突发需保留余量|
|通信|128 bit 半双工，RR，4 项队列，按 Head 传输|RR 提供轮转规则，未证明复杂优先级有稳定收益|
|Gamma|BG 提前生成，每 Bank 一个在途请求|保留前驱版本检查，省去每 Bank 本地 EXP|
|存储|B=32，布局 D，T=16，单个 4 KiB VTB 槽|多流热点或短生成优先评估 E。暂不为两条路径同时分配 SRAM|
|资源|每 Bank {chosen.bank_bytes:,} B，BG 另 {chosen.bg_bytes:,} B，总 {chosen.acg_bytes:,} B|物理存储账本含标签。块输出读写分离，Score 与 Weight 各一读一写，状态输入双读单写|
|精简|默认取消专用并发 SMU、四 Context、第二套 Softmax 和常开跨块 Gather 预取|未做工艺验证，保留实验开关|

此处“取消”仅指候选配置不默认启用。架构与工艺参数尚未冻结。""")
    fig(20,'约束下的候选')
    add("""## 26. 后续准备与复现

输出已提供 Bank、请求、Head、块、版本、页面与最后状态提交时间。该接口可供后续阶段使用。本次没有启动 ATT-EXP-04，没有执行全局 Head Mapping、MLA 或 Attention–Expert 协同。

在工程根目录运行 .venv/bin/python -B -m att_dram.experiments.run_att_exp_03。每次使用独立 UTC 批次。参见 [清单](manifest.json)、[冻结核验](frozen_audit.json)、[有效配置](resolved_config.json)、[原始表](raw/)、[Trace](traces/) 和 [本阶段源码](../../../pipeline/)。""")
    (d/'ATT-EXP-03_report.md').write_text('\n'.join(lines))
