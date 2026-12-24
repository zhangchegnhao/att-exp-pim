"""Generate the research note from saved point IDs and measured event summaries."""
import json
import pandas as pd


def report(s,d):
    def read(name):
        return pd.read_csv(d/'raw'/(name+'.csv'))
    def table(df,columns,labels=None):
        fields=columns.split()
        def fmt(x):
            if pd.isna(x):
                return '—'
            if isinstance(x,float):
                return f'{x:,.0f}' if x.is_integer() else f'{x:.5g}'
            return f'{x:,}' if isinstance(x,int) else str(x)
        def line(seq):
            return '| '+' | '.join(map(fmt,seq))+' |'
        return '\n'.join([line(labels or fields),line(['---']*len(fields))]+
                        [line(row) for row in df[fields].itertuples(index=False,name=None)])
    perf=read('reduction_performance')
    core=read('reduction_architecture')
    full=core[core.participants==16]
    r3=full[full.design=='R3'].iloc[0]
    cal=read('calibration')
    func=read('functional_regression')
    area=read('area_choice')
    select=read('architecture_selection')
    pareto=read('pareto')
    seq=read('sequence_length_sensitivity')
    long=seq.sort_values('length').iloc[-1]
    att=read('attention_type_comparison')
    smu=read('stream_priority').query('design=="R3"')
    t=read('t4_t8_reduction')
    bus=read('bg_bus_sensitivity')
    arb=read('communication_arbitration')
    lanes=read('srnu_lane_sensitivity')
    gamma=read('gamma_sharing')
    layouts=read('layout_reduction_comparison')
    buf=read('state_buffer_sensitivity').query('active==4')
    checks=read('candidate_validation')
    norm=read('normalization_performance')
    cfg=json.loads((d/'raw/point_inputs.json').read_text())
    multi=read('multistream_reduction')
    count=lambda df,col:'、'.join(f'{k} 共 {v} 点' for k,v in df[col].value_counts().items())
    def pivot(df,key,field='T_coupled',axis='design'):
        data=df.pivot(index=key,columns=axis,values=field).reset_index()
        data.columns=data.columns.astype(str)
        return table(data,' '.join(data.columns))
    def fig(i):
        p=next((d/'figures').glob(f'fig{i:02}_*.png'))
        return f'![图 {i}](figures/{p.name})'
    limits=[]
    for (arch,g),u in lanes.groupby(['design','group']):
        best=u.T_coupled.min()
        a=u[u.T_coupled<=best*(1+s['matrix']['tolerance'])].srnu.min()
        limits.append(dict(design=arch,G=g,lanes=a,best=best))
    appendix='\n'.join(f'- [图 {p.stem[3:5]} · {p.stem[6:]}](figures/{p.name}) · [SVG](figures/{p.stem}.svg) · [数据](figures/{p.stem}.csv)' for p in sorted((d/'figures').glob('*.png')))
    excerpt=checks.query('length==512 and group==8')


    note=f"""# ATT-EXP-04  分层 Attention 状态归约评估

**周期模型候选**　保留 A、Layout D 和 128-bit 共享 BG 总线。优先验证流式 R0 与 4 Lane SRNU。若 16 Bank 的 GQA-4 经常同时完成，或 PCH 上行流量受限，改用 R3 固定树。R1 给出专用归约的速度参照，R2 适用于禁止新增归约 FMA 的预算。

本批次包含 {len(perf)} 个唯一测量点，其中 {sum(perf.level==3)} 个采用联合事件模拟，另有 {len(cfg)-len(perf)} 组独立本地对照。表中时间单位为 PU 周期，容量单位为 B。所有时延来自离散事件模拟或明确列出的理论下界。未开展 RTL 综合、流片测量或整机 TPOT 评估。

## 1. 研究问题与范围

单步 Decode 读预填充的 KV。分片使每个 Query Head 产生多个未归一化局部状态。研究问题是这些状态应该送到何处、占用哪组 FP32 发射资源，以及下游阻塞会把下一批 QK 推迟多久。终点统一为归一化向量离开 PCH 输出口。未计入 KV 追加、输出投影、主机传输和其他算子。

## 2. 历史模型及冻结边界

00 提供 FP64 reference、块 Softmax、SMU 和误差阈值。01 提供 Temporal 发射、存储端口与 RAW 依赖。02 提供 D/E 布局、地址、DRAM 命令及 IDRAM 复核。03 提供 Bank、Job、Engine、共享 Fabric、Softmax 和原资源账本。四个历史批次的源码与输出逐文件验证，批次路径在 resolved_config.json 的 previous 字段。旧阶段文件、Exp-DRAM、第三方源和历史结果执行前后按内容比对，结果见 [冻结审计](frozen_audit.json)。未运行 Expert 实验。

## 3. Bank 与 ACG

每 Bank 16 个 FP16 乘法器、15 个 FP32 归约加法器、一个末端累加器和默认两条 FP32 FMA。A 为单 Context 共享发射，D 为双 Context 独立 SMU。B=32，Tile=16，d=128，T4。每 BG 共享一个 Softmax，双 EXP、4 路 MAX/SUM/SUB/转换、2 个 I/O 页、4 项 RR 请求队列。局部 Gamma 提前请求 BG EXP。

已有 IDRAM 组织向量为 {s['memory']['org']}，依次为 Channel、PCH、Rank、BG、Bank、Row、Column、Prefetch 与通道位宽。本次只取一个 PCH 的一个 Rank。四个逻辑 ACG 对应四个 BG，每组四个 Bank。共享命令流和返回链路，跨 BG 延用同 BG 的保守命令间隔。按 32 Token 块固定轮转，只有非空分片生成状态。参与数列给出分配上限，effective_banks 表示首个请求的实际数量。

## 4. 状态数学与身份

每个状态包含最大分数 m、指数和 l 与加权分子 o，均为 FP32。有效载荷 4×(128+2)=520 B。普通合并按新最大值分别缩放两侧。单 Gamma 以较大 m 为基准，令 γ=exp(−|m₁−m₂|)，对 l 和向量逐元素执行 high + γ×low。空质量绕过 EXP 和 FMA，全空输出零。最终只对完整覆盖做一次 o/l。

描述符校验请求、层、Query Head、KV Head、分片、版本及 Token 位图。合并要求相同身份、互斥覆盖，版本取较新者加一。发送记录目的节点，地址按所属存储区解释。位图供验证使用，物理设计假设固定分片、32 B 驻留标签与 8 B 链路短头，依靠预先建立的上下文索引还原身份。任意动态映射需要重新核算元数据。

## 5. 四种分层结构

{fig(1)}

同一 GQA-4、1,024 Token、T4、Layout D、架构 A。R0 集中在 PCH，R1 分层专用，R2 两级复用，R3 仅 BG 复用。默认 PCH 链路 256 bit，输出口 128 bit，归一化独立。

{table(core.sort_values(['participants','design']),'participants design T_local_only T_coupled tail Incremental_Reduction_Overhead state_physical',['Bank','架构','本地对照','完成','尾部','增量','状态逐跳物理 B'])}

{fig(2)}

## 6. 集中式流式基线

R0 在首个状态到达时申请对应 Head 的 Context，边收边合并。一个 FIFO 为多个逻辑上下文供数，首项通过读写端口初始化。每个 Head 的递推顺序串行，不同 Head 可交错。16 Bank 的四个 Head 向 PCH 发送 33,280 B 有效载荷。G=8、512 Token 时 R0 用 51,199 周期，低于 R3 的 51,636。相同 16 Bank 换为 G=4、512 Token，R0 用 27,230，R3 用 26,319。单一基线无法覆盖这两种到达分布。

## 7. Bank 复用与树

固定二叉树先做 1→0、3→2，再做 2→0，奇数项直接晋级。R2 将跨 BG 合并送回选定 Bank，最后一个完整状态仍送 PCH。R3 把每组结果交给共享 SRNU。每个非空 Head 的合并数为 N−1。共享发射时远端、局部 Merge 与 QK/PV 互斥，D 仍禁止两次 Merge 占用同一阵列。跨 BG 最后一轮在 R3 是流式累加，因此四 Bank 子树深度 2 与整条归约链深度不同。

## 8. 状态网络与逐跳流量

R3 每个完整 Head 的 BG 树边为 6,240 B，Bank 到网关另用 2,080 B，网关到 PCH 再用 2,080 B。R2 的跨 BG 路径还经过目的 BG 链路。R1 的 BG 累加器直接接上行总线。下表为 16 Bank 四 Head 的实际计数，含全部跳，输出另列。

{table(full,'design bank_bank bank_bg inter_bg bg_pch state_payload header_bytes padding state_physical output_physical')}

[逐跳表](raw/state_traffic.csv) 中 logical_bytes 为叶状态字节，transfer_bytes 按端到端发送计，state_payload 逐跳计，state_physical 包含各跳短头和拍对齐。状态包采用非抢占传输，默认每跳传播、反向切换和接收确认各 1 周期，ACK 走控制线。半双工时按端点编号区分方向。独立链路与三条局部点对点边均计宽度，非邻居回落共享总线。仲裁请求等待 96 周期后按年龄优先。

## 9. Gamma 服务

下表为 R3、G=8、1,024 Token。BG 共用队列后的 EXP 时隙，独立模式另建归约 EXP，PCH 模式集中发往一个 EXP。Early 在两个版本已确定且接收槽已分配后先发 m 和短头，集中累加仍等到输入入队。gamma_wire 含标量优先消息。局部 Gamma 独立列示。

{table(gamma.query('design=="R3"'),'gamma_mode T_coupled merge_gamma_wait gamma_wire soft_exp_wait additional_exp')}

Early 减少归约等待，但额外标量流量与 Softmax 竞争。默认保留共享 BG EXP，尾延迟敏感的 R3 可启用 Early。R0 的专用 PCH EXP 将该点从 101,776 降至 101,571，暂不为此部署专用 EXP。

## 10. PCH 微架构

单物理 SRNU 使用 Tag 检查、比较和 Gamma 接口、状态输入 FIFO、逻辑累加 Context、FMA 阵列、倒数与归一化、输出 FIFO。R2 只保留接收和最终归一化。未配置第二个物理 SRNU。输入、归约和输出均需持有相应信用。四条 FMA 完成一次合并至少需要 33 个发射周期。

## 11. 最终归一化

{table(norm.query('not fp16_out and reciprocal==8'),'norm T_coupled norm_service norm_wait rec_ops mul_ops div_ops')}

假设倒数 II=4，延迟扫描 4/8/16/32，标量除法 II=4、延迟 12，向量乘法四路、延迟 3，FP16 转换每周期 4 元素加 1 周期。FP32 与 FP16 分别输出 512 和 256 B。FMA 模式与归约争用同一阵列。保留倒数加独立乘法作为四方案共同对照，支持 FMA 复用作为节省乘法器的选项。完整结果见 [归一化](raw/normalization_performance.csv)。

## 12. 缓冲和所有权

Running 页按流及活动 Head 分配。局部写完后保持所有权，发送挂起、在途、接收写入及 ACK 期间均不得覆盖。接收槽在发包前预留。接收确认后转交，根状态就地更新，最终状态在归一化读完并写入输出页后释放，输出页待传输结束释放。队列满时等待项仅保留上游引用。独立缓冲采用两路读和一路写，每路 32 B/周期，输入 FIFO 另有接收写口。局部与跨 Bank 操作共用 Running 端口。原 Block Output 页借用仅在本地所有 Context 空闲时允许，另计 8 B 标量与 Tag，借用期间禁止新 QK。

{table(buf,'remote send fifo pcontexts reuse_page T_coupled remote_wait page_allocation_wait additional_B')}

R3 可用接收 2、发送 2、FIFO 4、PCH Context 4 作基准。一个接收槽复用输出页产生 478 个累计分配等待周期。分离存储更方便保证进度。单头 Score 页 128 B、Weight 页 64 B，未实现多页拼接。T8 的占用见图 13 和 16。

## 13. 三个模拟层次

Level 1 逐时注入状态。Level 2 从 03 的 smu_merge.csv 提取每个 Bank、Head 最后一次 SMU_COMPLETE，257 Token、4 Bank、G=4。最后到达 14,476，R0/R1/R2/R3 的尾部依次为 299、385、826、826。两者属于开环，不能推断后续 PU 反压。Level 3 同一事件堆内处理命令、数据、QK、Softmax、PV、局部合并、通信、跨层合并和输出。每个本地对照保留相同路由、仲裁和 DRAM 参数，关闭归约及其反压。长序列逐请求执行，未做线性外推。

{fig(5)}

## 14. 下界与校准

无协议头、无竞争的 128-bit 链路发送 520 B 需要 33 拍，物理 528 B。三条树边共 99 拍，1,584 B。2 Lane 合并 129 个 FMA 至少发射 65 拍。理想 Gamma 校准中共享总线的首轮两次发射在第 70 和 103 周期，Peer 同在第 70 周期。16 Bank 形成 12 次 BG 与 3 次 PCH 合并。四个单槽压力测试经 Ramulator IDRAM 接受 {int(cal.commands.sum()):,} 条命令。所有运行检查资源互斥、信用归还、覆盖、输出唯一性与最终队列清空。

恢复 03 原通信及无下游约束后，周期、MAC、读流量、合并、通信和容量均与历史行一致。04 联合本地对照另有每包传播和切换成本。

{table(cal[cal.check.str.startswith('B 03')],'check acg macs read_bytes merges score_bytes weight_bytes scalar_bytes gamma_bytes bank_bytes bg_bytes')}

## 15. 功能正确性

沿用 00 逐元素标准，FP32 Weight 的绝对及相对阈值为 1e−5、1e−4，FP16 Weight 或 FP16 输出均为 1e−3、1e−3。{len(func)} 组、{func.elements.sum():,} 个输出元素对比 00 FP64，{func.failed_elements.sum()} 个超差。FP32 权重与 FP32 输出最大绝对误差 {func.query('weight=="fp32" and output=="fp32"').max_abs.max():.4g}。覆盖普通公式、单 Gamma、正反序、二叉树、在线配对、非二次幂、全空、掩码、极端、并列及跨 PCH 未归一化状态。数值注入使用归约事件的真实完成顺序，周期矩阵使用元数据与覆盖校验。

开发时通用矩阵乘 QK 在 G=64 的极端输入有 46 个元素超差。沿用 00 的 16 Lane 树和逐字累加后通过，无阈值放宽。[独立诊断](raw/extreme_vs_fp64.csv) 保留该反例和同分数参考。跨 PCH 仅验证数学合并，未估算其性能。

## 16. 拓扑、到达和根节点

{table(read('reduction_topology').query('design=="R3" and group==8'),'tree start_rule depth T_coupled tail root_wait')}

Level 1 中到达为 [0,128,512,1024] 时，固定树 Eager 尾部 518，Barrier 为 551。联合 G=8 下，Ready 相比固定 Eager 减少 357 周期，约 0.69%，尾部减少 314。Load 根据已知 PU、SMU、队列与驻留选择根，未超过 Ready。轮转根在 A、压力优先下从 51,636 变为 51,606。优先固定根和 Eager 二叉树，重视尾部时保留 Ready。

## 17. 链路敏感性

{pivot(bus,'bus',axis='network')}

{pivot(read('pch_bus_sensitivity'),'pch')}

128-bit 下 Peer 节省 169 周期，需额外三条边。等 BG 总宽 512 bit 时，Shared 512、Dedicated 256×2、Peer 128×4 的结果见 [等通信对照](raw/iso_communication.csv)。改变单链路宽度也改变 Score 和 Weight 带宽。半双工五策略范围 {arb[~arb.duplex].T_coupled.min():,}–{arb[~arb.duplex].T_coupled.max():,}。保留带老化的 RR。PCH 64 bit 时集中输入更容易排队，256 bit 为候选工作点。所有宽度均为设计探索。

## 18. SRNU 宽度

以同架构、同 G 最快周期的 102% 为可接受上限，选择满足上限的最小宽度。阈值是本研究的工程假设。

{table(pd.DataFrame(limits),'design G lanes best')}

R0 跨 G=4/8 的最小共同配置为 4 Lane，R3 为 2 Lane。R3 若兼顾尾延迟可保留 4 Lane。每路 32 B 的 FP32 状态读口最多供 8 Lane，因此 16 Lane 与 8 Lane 同速。[宽度与 Context 复核](raw/pch_context_validation.csv) 单独改变 PCH 上下文数量。

## 19. PU 竞争

{table(smu,'arch priority T_coupled issue_stall root_wait next_request_delay')}

四流、每流 512 Token 的 A 中，压力优先比本地计算优先快 591 周期，即使累计发射阻塞更高。总等待可在不同 Bank 或请求间相互重叠。R3 的 1/2/4/8 Bank FMA 在 A 下分别为 51,928、51,636、51,503、51,406 周期。优先保留 2 Lane。

## 20. 独立 SMU 复评

{table(layouts,'arch layout design T_coupled arrival_spread tail')}

G=8 的 R3 从 A 切换 D 仅节省 79 周期，四流压力优先节省 618 周期。D 还增加一个 Context。A+D 布局作为默认组合，D 架构仅保留对照。E 的供数与到达改变了绝对时间，这组布局中最快的均为 R0。

## 21. T4 与 T8

{table(t.query('arch=="A" or group==64'),'arch group active T_coupled read_bytes head_burst tail running_B additional_B')}

在 G=64，A 的 T8 读量减半，完成从 404,042 降到 205,095，尾部却从 1,434 增至 2,565。Running 页和 128 周期窗口内的状态突发都需要单独考虑。测试内更高 KV 复用足以抵消归约压力。高共享可保留单 Context T8，未观察到稳定的双 Context 优势。

## 22. MHA、GQA 与 MQA

{table(att,'type group kv_groups heads T_coupled overhead_per_head')}

固定 128 Token。单 KV Group 表示 G 个 Query Head，完整形状固定 64 个 Query Head，按 KV 分区顺序执行，独立地址和标签。G=64 的同一行兼有两种含义。完整形状只有一个 KV Head 时才是 MQA。T4 在 G≥4 后每批仍需重读，因此本固定映射下完整形状出现平台。未做全局映射搜索。

## 23. 多流与不均衡

{table(multi.query('streams==16 and arch=="A"'),'pattern T_coupled throughput fairness max_residency')}

每流 256 Token，固定四 Bank。serial 按 Bank 连续处理同一流，interleaved 按块交错，staggered 每流错开 4,000 周期，hot 将奇数请求压到一个 Bank，balanced 轮转起始 Bank。吞吐以总请求数除以末次完成周期，公平性为请求延迟倒数的 Jain 指数。[逐请求结果](raw/request_completion.csv) 同时保留到达与完成。单点最多 16 个请求，样本不足以报告 P95/P99。

## 24. 资源、公平性和面积敏感性

{table(full,'design bank_fma bg_fma pch_fma total_fma additional_B additional_ports network_bits proxy')}

符号面积 A_total = A_bank_common + A_reduction_arithmetic + A_state_buffer + A_EXP + A_reciprocal + A_interconnect + A_controller。以基础 Bank 核为 1，按 [资源账本](raw/hardware_resource_count.csv) 和配置中的权重计算无量纲代理。FMA 权重 0.025/0.06/0.15，每字节 1e−5/1e−4/1e−3，其他权重见配置。中值用于默认选择。接收槽、发送槽、网关、输入 FIFO、独立读写口、MUX、路由、控制、标签、Gamma 队列、输出以及复用页面剩余标量均计入。等待列表以源状态和已预留 Tag 支撑。控制器按模块计数，布线距离和存储宏未标定。不能换算 mm²、功耗或 DRAM 容量损失。

Iso-Bank 见第 5 节。下表同时列出 44 条预算上限与严格 64 条。后者重分配 Bank 端宽度，不能将差异全归给拓扑。等通信见第 17 节。新增缓冲 16 KiB 在测试网格中均不可行，32 KiB 时 R1 的一槽组合最快，64 KiB 时 R0 四槽最快，见 [等缓冲表](raw/iso_buffer.csv)。不可行只针对该搜索集合。

{table(read('iso_fp32'),'budget design bank bg pch spare cycles')}

同一 A、T4、512 Token、G=8 的 {len(pareto)} 个点中有 {int(pareto.pareto.sum())} 个非支配点。先筛速度在最优 2% 内的点，再取成本最低者，九组权重下 {count(area,'design')}。结果不构成真实面积最优证明。

{fig(20)}

## 25. 关键路径和供数瓶颈

{table(full,'design T_first_local_state T_last_local_state T_first_reduction_start T_BG_state_ready T_PCH_state_ready T_final_output')}

R3 的末个局部状态在 {r3.T_last_local_state:,}，本地对照 {r3.T_local_only:,}。尾部 {r3['tail']:,}，增量 {r3.Incremental_Reduction_Overhead:,}，两者相差 {r3.local_shift} 个前置位移周期。首归约时刻取首次配对可调度，具体 FMA 发射另见 Trace。图 22 采用全批次最后里程碑切段，R0 无 BG 合并。分段反映暴露窗口，不能将各资源累计服务时间相加。QK/PV、其他 Bank、传输和 Gamma 重叠见 [重叠统计](raw/reduction_tail_latency.csv)，other_bank_overlap 为按执行节点累加，其余为时间并集交长。

{table(read('dram_link_sensitivity').query('design=="R3"'),'link T_coupled memory_wait Reduction_Overhead_Ratio')}

内部链路从 4 提高至 32 B/周期，R3 的增量占比由 0.84% 增至 4.01%，归约压力上升，供数仍影响总时间。1 Token 下增量占比 {seq.iloc[0].Reduction_Overhead_Ratio:.2%}。最长 {long.length:,} Token 用 {long.T_coupled:,} 周期，尾部 {long['tail']:,}，增量 {long.Incremental_Reduction_Overhead:,}，占 {long.Reduction_Overhead_Ratio:.3%}。

{fig(22)}

## 26. 架构选择

{table(excerpt,'design profile T_coupled additional_B total_fma')}

base 使用默认值。compact 使用单发送、单接收、两项 FIFO、两个 PCH Context。tuned 使用单发送、双接收、四项 FIFO、两个 Context 和 Early。名称仅为验证分组。多长度复核见 [候选结果](raw/candidate_validation.csv)。

1. 通用成本候选采用流式 R0、4 Lane SRNU、4 项输入 FIFO、4 个 PCH Context、每 Bank 两个发送槽、两个输出槽。无 Bank 远端接收槽。以共享 128-bit BG、256-bit PCH 和 BG EXP 起步，保留独立倒数与向量乘法。R0 对输入 FIFO 深度很敏感。
2. 16 Bank GQA-4 或上行受限优先评估 R3。固定最低编号根、Eager 二叉树、压力优先、双接收，先保留 4 Lane SRNU。R3 相对 R1 在 1,024 Token 慢 19 周期，少 8 条 FMA，但代理成本略高。若端口和路由代价高且允许增加 12 条 FMA，R1 仍有竞争力。
3. 无新增归约 FMA 预算时选 R2，仍需要归一化乘法器、倒数和输出接口。A 保留共享发射，G≥8 可按容量改 T8。固定 512 Token 网格中，允许新增 4 条 FMA 时 {count(select.query('budget_fma==4'),'design')}。选择表先按每格最快时间的 102% 筛选，再按中值代理和时间排序，资源约束变化时应重查。

{fig(21)}

## 27. 证据边界

这是候选时序和资源计数。控制、ACK、标量优先、短头、倒数和互连均为参数假设。R2 的目的接收信用覆盖末跳，转发期间保留上游网关，未建模真实布线和跨时钟域。没有 PCH 间时延、完整 MoE 系统、物理面积或真实 HBM3 测量。可选 R4、多个物理 SRNU、任意页组合、真实面积约束搜索不在本次结果内。没有把有限场景的无死锁断言扩展为任意流量的形式化保证。

## 28. 后续成本接口和复现

只提供接口，未启动 ATT-EXP-05。在仓库根目录执行 .venv/bin/python -B -m att_dram.experiments.run_att_exp_04 将创建新的 UTC 批次。原始输入见 [点配置](raw/point_inputs.json) 和 [实验索引](raw/axes.json)，点 ID 为排序配置 SHA-256 的前 20 个十六进制字符。与 [manifest](manifest.json) 中源码、配置和输出哈希一起使用。

~~~python
from att_dram.reduction import Reduction_Cost
case = Reduction_Cost(4, 4, 4, "coupled", {{"bus": 128, "pch": 256}},
                      {{"remote": 2, "fifo": 4, "pcontexts": 4}},
                      {{"design": "R3", "length": 512, "active": 4}})
print(case["metrics"]["Incremental_Reduction_Overhead"])
~~~

依次传参与 Bank 数、BG 数、单 KV 组 Head 数、到达模式、通信参数、缓冲配置和算术资源。active 控制 T4/T8。coupled 重跑联合和本地对照。传入每 Bank 一个周期或按 Bank、Head 展平的数组仅做开环回放。返回 metrics、requests、heads 和 resources。固定参与 Bank 数时 [跨 BG 增量](raw/cross_bg_increment.csv) 分开列出总差和归约增量差。[联合表](raw/reduction_cost.csv)、[分 Head](raw/head_completion.csv)、[分 Bank](raw/bank_completion.csv) 可直接查表。精确范围点与四个历史回放点均经接口复算。

### 图表索引

{appendix}
"""
    (d/'ATT-EXP-04_report.md').write_text(note)
