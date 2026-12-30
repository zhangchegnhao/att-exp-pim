from base import *
import platform,subprocess
def rows(n):return csvin(o/(n+'.csv'))
def get(n):return load(o/(n+'.json'))
def view(n,labels,keys,filter=lambda r:True):
    def pretty(y):
        try:return f'{int(y):,}' if y.isnumeric() else (f'{float(y):,.3f}' if '.' in y else y)
        except ValueError:return y
    return tab(labels.split(),[[pretty(r[k]) for k in keys.split()] for r in rows(n) if filter(r)])
def subsection(n,title,body):
    doc(n+'.md','# '+title+'\n\n'+body)
    return body
baseline=subsection('previous_stage_evidence_audit','既有证据及接口边界','''
依据 [输入摘要](input_checksums.csv) 复核 00A 的前置审计、B0 的架构选择及 1A 的拓扑、端口、时序与准入。00A 给出模型形状与软件基线，B0 固定 Architecture B，1A 以一个活动 IDRAM 和 16 个自研控制器完成局部闭环。1B 沿用 SYS-EXP EventEngine 作为系统调度者，GPU 和 Link 为 Mock。原版 Ramulator2、AttAcc 与 LLMSimulator 仅在独立回归中使用。

读取原生 HBM3-PIM 的时序值、地址译码、get_preq_command、check_ready 与 issue_command。自研 Domain 负责队列、CA、读写占用、刷新、Bank hold 和唯一 UID 返回。LRD/LWR 是研究接口。局部列命中仍等待合法开行、RCD、端口和前序占用，不生成外部 RD/WR。写数据结束后再等 21 个 HBM 拍才递增事务版本，属于保守模拟规则。构建阶段只在临时目录对 1A 控制器副本增补容量和时序条件，[差异](logs/domain.diff) 可逐行核查。

[输入清单](hardware_model_input_inventory.csv) 的 VERIFIED 限定为可核对的配置、资源和模拟行为。DERIVED 为条件推导，LITERATURE_BASED 为公开文档，ARCHITECTURAL_ASSUMPTION 为研究选择，SENSITIVITY_ONLY 仅用于扰动。缺资料和实质阻塞分别为 MISSING、BLOCKED。
''')
hbm=subsection('hbm3_reference_die_report','基准 Die 与物理作用域','''
[来源 S1、S14](area_source_evidence.csv) 给出 SK hynix 的八层 16 GB HBM3、16 Gb 核心与 1024 位接口参照。采用 16 Gib 数据位即 2 GiB/Die 的研究基准，八个 DRAM Die 外加一个 Base Logic。保留原模型 5.2 Gbit/s 每引脚，理论外部上限为 665.6 GB/s/栈，未套用厂商另一个速率档。HBM2-PIM 资料 S3 仅说明 Bank 内部署计算逻辑有工程先例。目标节点、实物 mm²、阵列宏、TSV 布线图仍未知。

原生 Ch/pCH/Rank/BG/Bank/Row/Column 几何为 16×2×2×4×4×16,384×32，32 B 一次，行宽 1 KiB，逻辑跨度 16 GiB。1A 候选按通道前后两组，将 pCH×Rank 四元组依次派到 D(0,4,1,6) 或 D(2,5,3,7)。Rank 不能定位物理 Die。每 Die 有 8 个切片、32 BG、128 Bank，三类 DRAM 的控制器按 Ch 共享，DQ 和 TSV 按 pCH 联合预留。切片不是可随意扩增的独立带宽源。

[Normal 模型](normal_dram_resource_model.json) 对应 D0–3，阵列、感放、译码器、Bank/BG 控制、TSV、冗余与布线均保留。外围按联合预算保留，没有把未知分项设为零。基准容量视为修复后对外数据位，不再扣一次未知 ECC。若商品密度口径不同，须重新核实冗余后行数。
''')
att_text=subsection('att_die_scaling_report','ATT 复制规则与局部限制','''
ATT-EXP-06 的实际硬件账本 147ef1001955104d5db0 按 copies × quantity 分层展开。每 Bank 对应一个 PU，含 16 个 FP16 乘法器、15 个 FP32 树加法器、1 个 FP32 累加器、2 个局部 FP32 FMA。整 Die 分别为 **2,048、1,920、128、256**。独立 dot 槽是上下文状态，不再复制算术单元。完整清单见 [ATT 资源分解](att_die_resource_breakdown.csv)。

四 Bank 共用一个 BG Softmax，整 Die 32 组、64 个 EXP 单元，MAX/SUM/SUB 各 128 个。每个切片共享一套 SRNU、R0 网络、S0 与描述符表，全 Die 因而有 8 套，SRNU 共 32 个 FMA、8 个倒数单元、32 个归一化乘法器。每切片为 16×19,870 + 4×2,816 + 144,832 = 474,016 B，整 Die 3,792,128 B。其中每 Bank 的 VTB、Query RF、输出各 4 KiB。每切片 128 KiB 描述符表已计入缓冲。保留 Extended-M6、Layout D、T1/T2/T4/T8 和原有选择规则。本次完整切片 GQA 选择 T8，其他模式沿用 1A 回归范围。
''')
exp_text=subsection('exp_die_scaling_report','EXP 复制规则与局部限制','''
Balanced 固定 G4、Layout B、L32、E3。G4 使连续四 Bank 在一个 BG 内组成 ECG，W2 指 Zipf 1.2 的合成画像负载。E3 在已知居民集合内静态按频率平衡负载。本轮保留原 16 居民夹具，未对目标模型画像或分类。L32 指单 Bank 每拍 32 B，候选同时有 32 条 MAC Lane，这两个 32 量纲不同。

每切片 4 ECG、16 Worker，整 Die **32 ECG、128 Worker、128 PU、4,096 MAC Lane**。Gate、Up 和 Down 复用 MAC，FP32 累加随 MAC 计价，独立物理加法器数待综合。每 Worker 保留 SiLU 64/64、MUL 4/64 的延迟和启动间隔、4 KiB 输入、8×32 B FIFO、8 B 激活区、两个 64 B 输出槽和 1,536 B Z。切片端点另有 8,448 B。整 Die 合计 838,656 B。每 BG 半双工总线与切片跨组链路均为 16 B/拍。有一个活动任务槽的 ECG 分别排队，软件等待队列的最大物理深度未知。诊断只注入有限任务，不推定无限缓存。

[ECG 绑定](ecg_physical_mapping.csv) 逐组列出两颗 EXP Die 的 64 个 ECG。每个专家各矩阵每 Bank 占 786,432 B，合计 2,359,296 B 即 2,304 行。四 Bank 必须同时持有同一槽。原 16 居民 E3 最忙 Bank 已使用 14,155,776 B，三种场景均通过。新增容量区间只证明存在匿名分片空间。
''')
area_rows=[r for r in rows('area_uncertainty_budget') if r['stress']=='baseline']
area_table=tab(['场景','Die','计算 %','缓冲 %','控制 %','互连 %','总新增 %'],[[x['scenario'],x['die'],*[f'{float(x[k])*100:.3f}' for k in ['arithmetic','buffer','control','interconnect','area']]] for x in area_rows])
method='''
选择固定外形，将每颗基准 Die 面积归一化为 1。未取得目标 DRAM 工艺库、可签核 RTL 和布局。绝对面积、工艺节点和功耗均为 N/A。没有按节点平方缩放，没有累加不同工艺的绝对面积，也没有从历史容量损失或 ATT 的 D 级代理回推平方毫米。

[来源 S13](area_source_evidence.csv) 为 ITRS 2001 Executive Summary 的表 1g/1h 与术语附录。其历史单元几何给出 SRAM/DRAM 位面积因子 16–25、四晶体管门/SRAM 约 2.5–3，宏利用因子分别采用 0.63、0.50。仅借用无量纲范围。三个联合压力点取 SRAM 比 25、20、16，门比由 3、2.75、2.5 倍对应 SRAM 得 75、55、40。阵列占比 f 取 0.50、0.55、0.70，参照历史爬坡、量产及引入期量级和 ATT-06 的 0.70 假设。参数表示有效密度和可用开销组合，不对应三个商业节点或统计置信区间。

用同一单元面积标尺估算两类逻辑。若数据位 B=2³⁴，门数为 G，缓冲位数为 M，则新增面积 a=f×(G×门比/0.50 + M×SRAM比/0.63)/B。阵列密度为 2 GiB/f。给定 B 和单元比，改变 f 会改变 Die 面积占比，但在阵列位损失中抵消。外形未知时绝对 mm² 作为符号 A₀ 保留，面积结果为 a×A₀。此结论不意味着工艺和阵列密度已独立测定。

[公式实现](source/resources_1b.py) 用 NAND2 计数，部分积 AND 两门、全加器九门、共享反相选择的 mux 三门。乘法按尾数 11/24 位阵列与指数路径计，FP32 加法估计含 27 位对齐及规格化移位。EXP、倒数、SiLU 各取一级乘加等价作为占位，未证明其精度与流水实现。控制按选择器、仲裁和索引，互连按扇入与位宽计，SRAM 覆盖全部已知 RF 与缓冲。多端口溢价、时钟树、长线、门控和物理拥塞可能显著增加开销。另对算术、控制、缓冲、互连各自重复一份及全部重复一份做压力测试。主估计局限于功能结构，不能宣称面积已实现。
'''
area_text=area_table+'''

Normal 新增为零。参考 ATT 的主要项是缓冲与算术，EXP 主要是共享 MAC。按计算资源计价一次，Gate/Up/Down 未按三套阵列相加。[面积分解](att_die_area_breakdown.csv) 和 [EXP 分解](exp_die_area_breakdown.csv) 记录原始门数和字节贡献。既有感放、译码器、控制、TSV 和修复区域作为不可挪用整体保留。未假设外围可免费接纳 PIM。
'''
subsection('area_model_report','统一面积方法与分解',method+area_text)
ct=tab(['场景','Die','损失 %','有效行/Bank','有效 B/Die','可分配 B/Die'],[[r['scenario'],r['die'],f"{float(r['loss_ratio'])*100:.3f}",r['rows_per_bank'],f"{int(r['effective_B']):,}",f"{int(r['usable_B']):,}"] for r in rows('capacity_loss_breakdown')])
captext=subsection('capacity_model_report','有效容量与可分配地址',ct+'''

每个 Bank 同比例裁剪末端行。主模型无可证明的可复用空白，取可复用面积 0。先求 max(0, a−可复用面积)，再除以阵列占比，乘 16,384 并向上取整得损失行数。每行 1 KiB，余下按 16 KiB 页向下取整，再留一页作为最小运行时尾区。该尾区是按实际 ATT 页粒度选的测试预留，目录也放在其中。真实 ECC 和运行时需求变化须重新计算。新增外围与布线代理一起挤占阵列，未假设可替换原感放和译码器。

保留原逻辑地址编码。每个请求在入队前检查 Bank 内偏移加 32 B 是否超出可分配上界。共 3,072 次末笔合法请求、6,144 次越界拒绝、27 次非法分配拒绝。三场景都再次验证普通写和 ATT 本地写的末地址 RAW 版本。[逐 Bank 范围](usable_address_ranges.csv) 和 [验证结果](capacity_validation_results.json) 可直接核对。容量裁剪不改变底层 JEDEC 预设或缩短刷新时间。
''')
def traffic(k):return view(k+'_bandwidth_budget','场景 层级 名义GB/s 端口上界GB/s 窗口GB/s REFab','scenario level peak_GBs constrained_port_ceiling_GBs observed_GBs refresh')
atbw='''
每个切片 S0 以 16 B/2,000 ps 运送 32 B，名义 8 GB/s。等价每拍 128 bit 服务量，真实物理线宽未证。单 Bank 每拍使用 16 个 FP16 时需 16 GB/s 新操作数，T8 理想复用下约 2 GB/s，16 Bank 同时发射仍需 32 GB/s。S0 无法保证所有 Bank 满速。Query 单播、VTB、BG Softmax、R0 及 SRNU 延续原资源限制，不从 S0 另扣同一段延迟。参考 GQA 的 262,144 B 读对应 1,048,576 次 MAC，闭环任务平均 3.829 GB/s。

'''+traffic('att')
exbw='''
EXP 每 Worker 每拍最多获得 32 B。BG 授予上限为 1、2、4 路时，按 Bank 编号取模绑定端口，分别提供 32、64、128 GB/s 的名义本地服务。两路设置参考原 P32 并行数，仅作为限制 L32 供给的夹具。完整 128 Bank 的 4,096 GB/s 是算术上限。BG 组合、行冲突、持有、排队、对齐和刷新均会降低观察值。

'''+traffic('exp')
l32='''
每个 32 B 片段只有 16 个 FP16 权重。要每拍连续发射 32 个独立权重，单 Worker 要 64 B/拍。原 Stream 用可用元素数与 Lane 数取最小值，允许部分发射，FIFO 暂存不能弥补长期缺口。1A 单专家逐片段对照中 Gate、Up、Down 各 98,304 个片段，合计 294,912 个，9,437,184 B、4,718,592 次 MAC。未使用跨 Token 权重复用。原四路与单路分别为 239,650、654,507 拍，本轮在容量受限的兼容设置下复现两值。**L32 能推进原 PU，持续满足 32 个新权重/拍为 NO_GO。** 不增加端口或改 Lane 数。
'''
shared=subsection('physical_constraint_uncertainty','控制器时序边界','''
依据 JESD238A §3，通道内两 pCH 共享行、列总线，行列可以半独立发令。1A 的合并槽作为保守对照。分离模型只把外部 RD/WR 放进列槽，ACT 的 1.5 拍向上取整为 2 拍，PRE 等保守保留 1 拍。设备就绪、Bank、外部 DQ/TSV 约束都保留，不给 LRD/LWR 强加外部 CAS。候选混合组 480 笔，合并与分离分别为 1,237,321 和 1,215,020 ps，分离时 108 次同行列并发。每组外部 5,120 B、本地 10,240 B。仅代表该命令序列。

nREFI=5,070、nRFC=456。原同步维护与按通道序号错开 1/16 周期的夹具均验证写后读。两次实验末笔读时刻相同，累计排队分别为 12,502,731 和 1,963,257 ps，观察窗口内刷新次数不同。写可见性仍在传送末尾加 21 tCK。错相只改变起相，未缩短刷新或免除 PU 持有。见 [刷新表](refresh_sensitivity.csv)。

局部列间隔 II 取仅 hold、4、6 tCK，参照 HBM3-PIM 的 nCCDL 与 nCCDAB。启动附加为 0 或 2 拍，读写换向附加为 0、3、11 拍，分别借用 nCCDS、nRTW、nWTRL 的量级。同 BG 加 4 拍间隔用于压力测试。零附加保留原开行、RCD、端口传送与 hold。以上均为参数扰动，不认定本地列与外部指令等价。短窗口 EXP 读从 44.111 降至 29.540 和 22.001 GB/s。同 BG 施压为 9.141 GB/s。ATT 交错读写在换向 11 拍时由 4.667 降至 3.152 GB/s。短测可能未跨刷新，完整流另列。
''')
subsection('bandwidth_model_report','带宽需求、服务窗口与共享约束',atbw+'\n\n'+exbw+'\n'+l32+shared)

stack=view('stack_capacity_budget','场景 有效总B Normal可用B ATT可用B EXP可用B 总可用B 专家槽','scenario effective_B Normal_B ATT_B EXP_B usable_B EXP_slots')
system=view('system_capacity_feasibility','栈数 最小冷专家数 最大槽位 Normal余量B 区间','stacks cold_min cold_max normal_slack_B interval',lambda x:x['scenario']=='reference' and x['workspace']=='prompt_workspace')
model_text='''
按 [Qwen3-30B-A3B 配置](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json) 和仓库 YAML 独立累加。48 层、隐藏维 2,048、GQA 32/4 头、头维 128、每层 128 个路由专家、Top-8、共享专家 0、中间维 768、词表 151,936。输入嵌入与 LM Head 不绑权，无额外投影偏置。计入每层输入和后归一化、Q/K norm、末层 norm 和 Router。官方 BF16 与模拟 FP16 同为两字节，不代表数值等价。

[权重清单](model_capacity_inventory.csv) 非路由专家部分 3,082,186,752 B，6,144 个层内专家合计 57,982,058,496 B，总计 **61,064,245,248 B**。与公开索引 metadata.total_size 交叉核对。未加载完整权重，也未将本机 Qwen2 元数据用于 Qwen3。最大 F06 使用 2,048+16−1=2,063 个 KV 位置。K 和 V 的逻辑字节为 4×48×4×128×8×2,063 = **1,622,409,216 B**。页化为 1,635,778,560 B，另需 1,754,112 B 描述符，已计入片上表容量，不占第二份阵列空间。
'''
pool='''
4:2:2 按 4 个 Normal、2 个 ATT、2 个 EXP 求和。每 Bank 尾部一页独立预留，EXP 目录每居民取 12 个 64 位矩阵分片指针和 4 个 32 位标识，共 112 B，放入该尾区。其余为预留，并非已测运行时峰值。Normal 权重按页条带分布，九 MiB 专家组整页对齐，无复制。另保留有限工作区，包括两个 FP16 隐状态、QKV、Router 和末步 FP32 logits。全提示词夹具使用 311,050,240 B，未对真实算子暂存、分页器、全量 logits 或激活生命周期做保证。

'''+stack+'''

单栈每种 PIM 各有 16 个切片。EXP 64 个 ECG，每组 6 槽，共 384 个专家。可驻留权重 3,623,878,656 B，小于可分配的 EXP 总空间。每组残余不足整槽，不能拼接到别组。没有确认目标 GPU 的封装栈数。以下 1–9 栈是从单栈到 Normal 可独自容纳全部权重附近的数学测试区间，不对应产品清单。
'''
interval=system+'''

令 C 为冷专家数量，单位为 (层, 专家) 对。下界为 max(0, ceil((按页对齐非专家权重 + 工作区 + 全部专家权重 − Normal 可用量)/9 MiB))。上界为 min(6144, 64 × 栈数 × floor(单 Bank EXP 可用量/2.25 MiB))。另需 KV 每 Bank 和每切片目录均符合限制。表中余量取冷槽用满时的 Normal 余量。完整工作区和精简工作区分别列在 [容量矩阵](system_capacity_feasibility.csv)。

仅按裸字节权重至少需要 4 栈。加入 4:2:2 归属和局部分片约束，五栈至少要求 1,957 个冷专家，最多容纳 1,920 个，Normal 尚缺 348,176,384 B。精简工作区下仍差 5 个专家槽。**在这三种预算和指定映射内，最小为 6 栈，即 24 Normal、12 ATT、12 EXP 共 48 颗 DRAM Die，另有 6 颗 Base Logic。** 全提示词口径 C 取 1,048–2,304，精简工作区取 1,016–2,304。三种场景的两个完整工作区端点共 36,864 条 [逐 Bank 核验](six_stack_bank_witness.csv)，不指定实际冷热身份。

按每层每请求独占一个逻辑上下文，常驻多个上下文可顺序使用切片。用原 AllocateKVCache 校验 Extended-M6 的布局，单上下文每个头每 32 个位置一页，活跃 8 Bank 中最忙者需 ceil(T/64) 页。描述符为 408 + 64×ceil(T/32) B。按切片均匀放置上下文，最多 ceil(48×batch/(16×栈数)) 份。未腾挪空闲 Bank。每个限制点还受 40,960 模型上限约束。这是绑定规则下的静态容量边界，未证明多上下文切换链路。

六栈、batch 8 时，保守、参考、乐观分别可保留 **13,952、14,528、14,912** 个位置/请求。参考逻辑 KV 为 11,425,284,096 B，低于 ATT 可分配 22,850,568,192 B，主要受固定活跃 Bank 限制。[KV 上界](kv_capacity_limit.csv) 包括 162 项组合。
'''
subsection('die_ratio_feasibility_report','固定 4:2:2 的容量条件',model_text+pool+interval)
robust=subsection('robust_feasibility_report','稳健性与失效点','''
三个场景均保持同一逻辑几何、基准数据位、PU 候选和时钟。控制器参数与单元成本组成联合压力点，不声称二者由同一工艺必然决定。单变量试验见 [敏感性总表](sensitivity_results.csv)。在这些假设下，五栈均不足，六栈都可容纳最大 F06，无仅在乐观场景成立的 F06 栈数。六栈 batch 8 的 14,529–14,912 个位置只在乐观场景可容纳。EXP 的第七槽要求每 Bank 至少 16,515,072 B，三个场景都不足。

最敏感的边界是每个 ECG 的最忙 Bank 和 Normal 剩余空间。两类逻辑与缓冲成本都加倍时，保守、参考、乐观 EXP 分别只有 5、5、6 槽。前两者已放不下原 E3 的六槽峰值，不能沿用本次 E3 绑定准入。压力测试没有暗中重新部署居民。主场景保守 EXP 比 6 槽仅多 638,976 B/Bank。ATT 对多端口 RF 成本和活跃 Bank 数敏感，EXP 对局部列间隔、BG 授予数和片段吞吐敏感。功耗、能耗和热预算为 N/A，未建模约束可能进一步降低并发度。
''')
diagnostics=view('pu_closed_loop','设备 条件 本地拍 供数等待拍 缓冲等待拍 任务GB/s','device config cycles stall buffer_wait GBs')
run_text=diagnostics+'''

ATT 的缓冲等待取 FIFO wait，EXP 取权重请求队列满等待。等待为各 Worker 或 Bank 累计，不加回关键路径。参考端口下同专家双 Token 为 768,595 拍，随后同域四专家为 1,238,599 拍，16 Worker、4 ECG、1,179,648 个请求返回，分配峰值 256 B，已到达数据峰值 32 B。FIFO 满计数与队列满计数分别记录。完整 [双 Token](two_expert.json) 与 [四 ECG](four_expert.json) 的 domain 是同一实例的累计值，任务自身用 returned 和 cycles 区分。

[ATT 八切片](eight_slice_ATT.csv) 和 [EXP 八切片](eight_slice_EXP.csv) 分别在一颗 Die 的 8 个不同通道顺序运行原计算夹具。另以并发发生器向 128 个 Bank 各注入 2,048 或 8,192 笔 32 B 事务。按每个通道有限队列重试，逐个领取完成，所有长窗口都跨刷新。速率取有效字节×1,000/末笔完成 ps，含冷启动、排队和刷新。参考长窗为 ATT 38.472、EXP 508.770 GB/s。参考映射下切片分处不同通道，负载相同且同步刷新，因此某些聚合值接近单切片的八倍，原始计数来自独立请求。未同时运行八个完整计算后端，不能用上述数值报告推理速度。

[新配置持续性验证](limited_persistence.json) 使用同一域进行写、两次 Append、ATT、EXP 和 VTB 排空。311,971 笔全部完成，4,960 条 REFab，待处理为 0。混合组在同通道共享 CA，独立组在不同通道，测试没有引入推理重叠策略。
'''
gates=view('admission','项目 准入 范围','item status basis')
titles='候选栈 ATT组织 EXP组织 资源规模 面积分解 有效容量 面积与损失 ATT供需 EXP供需 并行窗口 命令与列时序 栈数与容量 专家区间 证据等级'.split()
figs=tab(['图','主题','文件'],[[i,title,' · '.join(f'[{ext.upper()}](figures/fig_{i:02}.{ext})' for ext in ['pdf','svg','png'])] for i,title in enumerate(titles,1)])
compare=get('replay_comparison') if (o/'replay_comparison.json').exists() else None
match='独立批次 '+compare['reference']+' 的 [27 个确定性输出](replay_comparison.json) 与本批次 SHA-256 相同。' if compare else '当前批次未做独立结果比较。'
doc('SYS-EXP-00B-1B_report.md',f'''# SYS-EXP-00B-1B　异构 DRAM-PIM 完整 Die 资源、面积、容量与带宽建模

批次 {o.name}　·　Architecture B　·　**CONDITIONAL_GO**

[实验状态](experiment_status.csv) · [准入判断](integration_readiness_updated.json) · [硬件配置](heterogeneous_hardware_baseline.yaml) · [证据来源](area_source_evidence.csv) · [图件总览](figures/overview.png)

## 1　实验摘要

**4:2:2 在给定模型、匿名分片和工作区约束下，六栈可以构造合法布局，五栈不够。** 六栈的冷专家数量区间为 1,048–2,304 个层内专家。参考面积模型给出 ATT、EXP 新增开销分别约为基准 Die 的 6.14% 和 4.75%，对应按行裁剪 11.16% 和 8.64%。这些是归一化敏感性估计，芯片实值仍未知。S0 和 L32 能推动原 PU 完成任务，均不能保证持续满发射。

A–G 共 41 项限定测试通过，涵盖资源实例、解析恒等式、分配合法性、周期级诊断和历史回归。通过项包括预期的溢出拒绝与不可行配置。准入限于可追溯的资源建模。正式端到端性能为 NO_GO。

## 2　前期成果继承
{baseline}
## 3　HBM3 基准物理资源
{hbm}
## 4　完整 Att-DRAM Die
{att_text}
## 5　完整 Exp-DRAM Die
{exp_text}
## 6　统一面积方法
{method}
## 7　PIM 新增面积

{area_text}
## 8　有效容量与损失

{captext}
## 9　Attention 内部带宽
{atbw}

## 10　Expert 内部带宽
{exbw}

## 11　L32 与计算发射
{l32}
## 12　命令、刷新与本地列时序
{shared}
## 13　完整 Die 联合模拟

{run_text}
## 14　异构 Stack 容量预算
{model_text}
{pool}
## 15　全模型部署可行区间

{interval}
![冷专家区间](figures/fig_13.png)

## 16　面积、容量和带宽不确定性
{robust}
## 17　硬件模型配置与复现

[配置入口](heterogeneous_hardware_baseline.yaml) 指定每类 Bank 的可分配上界，按 Normal、ATT、EXP 固定顺序。DieDomain 必须显式选择 conservative、reference 或 optimistic。ii、setup、turn、bg_gap 均用 HBM 拍，s0 用每 ATT 拍字节数，grants 表示每 BG 端口数。运行时校验拓扑与底层时序。没有在最终延迟上乘修正量。使用 [本轮扩展](source/extend.py) 与 [原计算入口](source/simulate.py)，原始 1A 不直接解析新增字段。

保留 sys-exp 和 moe-pim-research 的同级布局、历史实验及 .venv、已编译的 Ramulator 和旧动态库、原版 Git 对象和构建依赖。需 C++20、CMake、Python、GNU time、系统 Poppler。进入本批次目录运行以下命令，复现结果写新目录。单独复制本报告目录不足以重建依赖。

    sha256sum --quiet -c artifact_checksums.sha256
    bash reproduce.sh

## 18　原始模块回归与保护

两轮各 230 项原始测试通过。B0 的 18 项输出与历史逐字节一致，保留既有四项 BLOCKED。重跑 1A 包括拓扑、原 PU、仲裁、写可见性和持续状态，33 个确定性输出一致。{match} [原件保护](protection_check.json) 比较了 10,053 个研究文件、1,355 个既有系统文件、HEAD、状态和 tracked diff。原研究审批状态不变。

开发时短流量夹具有一组在首次刷新前结束，未纳入持续服务表。已增大样本并逐通道独立供给，断言每组覆盖刷新。另修复诊断脚本漏导入，PDF 改用系统渲染器。独立批次首先完成计算、回归和快照，待归档脚本就绪后补做打包。初版诊断失败保留在 run01/logs/short-window.log 与 import-error.log。

## 19　适用范围与缺口

[待核参数](missing_parameters_updated.csv) 仍包括实际封装、工艺、阵列损失、局部列间距、功耗、外部通信、GPU 性能与真实路由。栈数是容量变量。没有指定商业 GPU，未确认主机直接访问 EXP 权重的 Prefill 合法性。容量见证不包含所有可能的运行时工作区、缓存副本或跨栈开销。未进行正式冷热门分类、优化或论文性能测量。

## 20　SYS-EXP-00B-2 准入

{gates}

建议后续审查六栈容量见证和每 ECG 六槽条件。若最忙 Bank 少于 14,155,776 B、目标封装少于所需栈数，或实际运行时突破已列边界，应重新判定。使用真实路由还需独立画像与评估数据。1B 到此停止，未启动 2，未冻结 Hetero-PIM-Base-v1。

## 图件索引

{figs}
''')
save('experiment_manifest.json',dict(experiment='SYS-EXP-00B-1B',batch=o.name,commit=get('protection_check')['git'],inputs='input_checksums.csv',
    architecture='B',hardware='heterogeneous_hardware_baseline.yaml',controller='logs/domain.diff',scope='analytical and bounded cycle simulation',figures=titles,
    tests=dict(Counter(r['status'] for r in rows('experiment_status'))),python=platform.python_version(),compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
    run='bash reproduce.sh',source='source.sha256',artifacts='artifact_checksums.sha256',independent_matches=compare['count'] if compare else None,
    approval_changed=False,started_2=False,frozen=False))

