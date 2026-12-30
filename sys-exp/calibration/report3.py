from base3 import *
import platform
def tab(keys,values):
    return '\n'.join('| '+' | '.join(map(str,x))+' |' for x in [keys,['---']*len(keys),*values])
def text(n):return (h/n).read_text().strip().split('\n',1)[1].strip()
def fmt(x):return f'{int(x):,}'
def csvrows(f):return rows(h/(f+'.csv'))
env=get('gpu_environment_manifest.json')
assert get('endpoint_byte_checks.json')['status']=='PASS'
cal="""[基准脚本](gpu_benchmark_scripts/benchmark.py)按算子独立分配输入，固定两种精度、Prefill 的六个批次长度组合和 Decode 的三个单步批次。CUDA 入口设计为每点预热 20 次、采样 100 次。当前流的起止事件计设备区间，等待末事件后另记主机墙钟，独立记录提交耗时。设备区间可能含多内核提交空隙。空闲同步用主机时间，单元素加法只做代理。缓存模式分为稳定态与区间外 128 MiB 写压力，后者不保证冷缓存。

表中 770 个形状及精度组合包含基础算子 360 个、专家 316 个、Attention 72 个和本地诊断 22 个。两种缓存模式展开为 1,540 行。本次仅执行环境探测、全形状 meta 运算和缩小的两种精度 CPU 功能检查，因果 GQA 另与 FP32 分解比较。真实设备预热和采样次数都为 0。[测量记录](gpu_operator_measurements.csv)全部 BLOCKED，原始 JSONL 留空，空值不能解释为零耗时。

后续在独立目录运行 CUDA 入口，用 profiler 核对实际内核，复核测量前后设备清单、时钟、功耗和并发进程。原始样本保存 GPU Event、主机提交和同步墙钟，汇总中位数、均值、P95、总体标准差以及峰值 allocated 和 reserved。仅人工审查后可启用建表。未验证的后端、降频和干扰样本不得并表。"""
doc('gpu_calibration_report.md','# GPU 标定协议与执行边界\n\n'+cal)
model="""[GPU 适配器](gpu_adapter.py)支持四种口径。A 对已审查的设备、算子、阶段、精度、实现、缓存、批次和形状精确查表。B 仅在同一专家系列的相邻已测行数之间线性插值，禁止外推。C 在相同线性算子族内使用 LLMSimulator 的 FLOP 和理想字节数，以各样本时间除以特征得到候选系数，枚举两系数并最小化训练集平均相对误差，预测两项耗时的较大值。D 只输出可核算的分析特征，缺少可验证速率时不生成时间。

专家 Decode 留出 3、6 行，Prefill 留出 3、6、48、384、1536 行。训练与留出分开，验证拒绝重复键和越界。B 预留 168 组，C 预留 84 组。A 还需要独立重复测量。使用 |预测−实测|、绝对误差除以正实测、相对误差均值乘 100%、最近秩 P95 和最大值。当前没有合格样本，[查找表](gpu_latency_lookup_table.csv)只有表头，[误差结果](gpu_model_validation.csv)与[模型](gpu_operator_latency_model.json)均保留空值。所有 1,540 个无测量请求均被拒绝。"""
doc('gpu_model_error_report.md','# 模型与独立留出\n\n'+model)
path="""[路径表](communication_path_inventory.csv)与[权限表](device_access_permission_matrix.csv)区分已验证的局部接口和候选端点。A 连接 Normal 与 GPU。各栈从热权重起点在独立 1B 域读取 4 KiB，端口 0 和外部字节核对通过。常规 GPU 权重和工作区访问在 Mode A 内归属完整算子，探针不向该算子加时。A 方向测试仅复核外部接口，未同时模拟 GPU 计算。

B 将 Query、增量 K/V 或 Prefill 初始 KV 送到 ATT 切片。Prefill 的 Query 在 GPU 使用。ATT 的 KV 落阵列、VTB 旁路及排空由原 ATT 负责。C 在结果可见后送回 GPU。D 将激活及任务标识交付 EXP 的 ECG 端点，E 在输出收集后带归位标识返回。B 至 E 使用已映射地址确定端点，不授权 GPU 读写对应权重或 KV 阵列。F 关闭。候选路径经共享 GPU 接口、栈内控制器、CA、PC 的 DQ 与 TSV、Base Logic 和暂存，不经额外 Normal 中转。PIM 局部端口只在 Die 执行阶段使用。

按模型维度，单 Token 每层 Q 为 8,192 B，K、V 各 1,024 B。按任务书 2 B 口径，Attention 和单专家输出分别为 8,192、4,096 B。ATT-06 的 precision.output 与 Expert Phase B 文档、1A system_run.py 使用 FP32 输出，故 C/E 分别预算 **16,384、8,192 B**。单个冷任务输入为 4,096 B。原始格式传至 GPU 后再显式转换或以 FP32 合并。BF16 参考计算与 FP16 PIM 间的转换精度和开销仍待测。

[负载表](communication_payloads.csv)以每层每步为单位，批次内乘有效 Token 数，Prefill 为 B×L，Decode 每步 B，共 15 步。按冷任务数 0、1、8 列边界，不假设真实占比。一次专家任务传输一份，内部广播、分片交换和收集不再计入外部字节。模型假设每条消息独立，16 B 控制信息占一个 32 B 突发，包含身份或完成标签，另外 16 B 对齐。消息键关联控制表，复杂描述符若需额外传输须重算。"""
doc('communication_path_spec.md','# GPU 与异构 HBM 路径\n\n'+path)
link="""时钟 769 ps、32 B 突发和 nBL=2 继承 1B。单个 PC 的取整时钟上界为 20.806 GB/s。为检验共享约束，采用一条双向串行服务通道。保守、参考、乐观分别以每突发 4、2、1 倍 nBL 占用。设倍数为 m，建立、完成和同步分别为 2m、m、m 个时钟，均为显式敏感性假设。它们用于覆盖有限服务与控制成本，不对应实测协议。单栈标称 665.6 GB/s 不作为 GPU 可获得带宽。全程没有将 PCIe 或设备复制当作 PIM 通道。

服务时间等于建立、数据与头部突发、完成和同步之和。开始时刻取到达与所有占用资源释放时刻的最大值。排队等于开始减到达，端到端消息跨度由完成减到达得到。事件引擎仅接收服务时间，不重复加排队。按整条消息保守占用所有资源直到同步完成。单消息数据上限 16 KiB，超长端点请求要求按协议拆分。控制器命令、物理队列和总线的精确逐拍联合仲裁仍待验证。

[120 个隔离诊断](communication_latency_sensitivity.csv)覆盖五类路径、八种长度、三种服务参数。举例在 reference 敏感性场景中，8,192 B 的孤立 B 消息连同一头部突发共 8,224 B，模型服务时间为 796.684 ns。该数字仅属于测试参数。真实链路、启动与同步测量均为空。"""
doc('communication_calibration_report.md','# 通信开销与证据等级\n\n'+link)
multi="""[通信适配器](communication_adapter.py)接收 B-2 注册表和[参数](communication_scenarios.yaml)中的单一场景。resolve_stack_address 解码 34 位栈内地址和外层栈号，检查 32 B 对齐、Bank 空洞与角色。can_accept_transfer 检查信用，submit_transfer 返回预约完成时间，advance_system_time 单调推进，poll_completed_transfers 仅交付一次并返还信用。跨栈移动没有免费捷径，栈间直接复制没有获准接口。

每个栈独立命名 16 个控制器、32 个 PC 数据与 TSV 域。诊断用每通道 4 个、GPU 总计 8 个在途描述符，后者是软件测试参数。共享 GPU 服务限制所有栈，未按六倍带宽计。六组双栈或六栈同时到达测试与原 SYS EventEngine 的开始、排队和完成时刻一致。另有 68 条双向端点字节测试，关联真实映射及合成 P2 身份。该测试只核验消息，不将输入输出之间的空白当作 PU 耗时。

原 DRAM 探针逐栈重置。尚未将六套 Bank、刷新、控制器和 PU 局部状态共同推进。MULTI_STACK_TIMING_EXECUTION = NOT_VALIDATED。"""
doc('multi_stack_communication_spec.md','# 六栈通信资源\n\n'+multi)
ready=get('integration_readiness_updated.json')
labels=['执行边界','基础算子覆盖','专家行数','Attention 覆盖','模型数据可用性','待验误差点','通信路径','通信敏感性','六栈资源','Prefill 路径','缓冲生存期','容量负例','时间归属','集成准入']
figs=tab(['图','主题','格式'],[[i,l,' · '.join(f'[{ext.upper()}](figures/fig_{i:02}.{ext})' for ext in ['pdf','svg','png'])] for i,l in enumerate(labels,1)])
matrix=tab(['项目','判定','依据'],[[k,v,ready['scope'][k]] for k,v in ready['status'].items()])
rates=tab(['通信场景','共享服务上界 GB/s','证据'],[[r['scenario'],round(float(r['shared_service_ceiling_GBs']),3),r['grade']] for r in csvrows('communication_bandwidth_budget')])
bud=tab(['案例','峰值逻辑 B','新增预留 B','Normal 余量 B'],[[r['case']]+[fmt(r[k]) for k in ['peak_logical_B','additional_B','free_B']] for r in csvrows('updated_runtime_workspace_budget')])
doc('SYS-EXP-00B-3_report.md',f"""# SYS-EXP-00B-3｜GPU 算子性能与通信链路标定

本批 {h.name} · Architecture B · Qwen3-30B-A3B · **CONDITIONAL_GO，仅限后续采集准备**

## 1. 实验摘要

本轮交付了可复用的 GPU 基准、受限查表与插值接口、六栈通信资源接口、原 EXP 后端多 Token 验证、工作区部署及时间去重检查。**没有获得当前目标形状的真实 GPU 时延，也没有完成 PIM 物理链路标定。** 正式端到端性能模拟维持 NO_GO。

[实验矩阵](experiment_status.csv)覆盖 A 至 L 共 35 项，21 项 PASS、11 项 BLOCKED、3 项 NOT_VALIDATED、0 项 FAIL。通过项中没有真实 GPU 标定项目。[按证据分组统计](experiment_counts.json)分开记录历史、CPU、解析推导、模拟、敏感性和 Mock。[输入哈希](calibration_evidence_register.json)及[地址审计](address_binding_audit.csv)保留来源。沿用六栈，每栈 4 个 Normal、2 个 ATT、2 个 EXP。96/32 与 pilot 身份只作诊断。

## 2. GPU 参考平台选择

{text('gpu_reference_selection_report.md')}

## 3. GPU 软件及硬件环境

[本机清单](gpu_environment_manifest.json)显示 PyTorch {env['pytorch']}，CUDA 可见设备 {env['visible_count']} 个。没有 /dev/nvidia 设备，nvidia-smi 无法连接驱动，ncu 不可用。实际显存、驱动与运行时、cuBLAS/Lt、BF16/FP16 设备支持、MIG、时钟、功耗、占用和计数器均无法核实。没有租用实例或进行大规模采集。现有 CPU 软件暴露 grouped API，目标 GPU 支持性未验证。

## 4. 算子标定方法

{cal}

[矩阵](gpu_operator_benchmark_matrix.csv)与[操作说明](gpu_benchmark_scripts/README.md)随批次交付。精度按 BF16 与 FP16 分表查询。GPU CUDA 分支尚未运行验证。

## 5. Prefill 算子测量

B 为 1、4、8，输入为 512、2048，投影行数为 B×L。Q 权重 [4096,2048]，K 和 V 各 [512,2048]，O 为 [2048,4096]，Router 为 [128,2048]。Embedding、Norm、残差、Q/K Norm、RoPE、门控、Top-8、Gather、Scatter、Combine、末位归一化与采样均有独立入口。LM Head [151936,2048] 默认只投影末位。全位置词表输出仅作独立压力项。设备耗时未知。

[Attention 矩阵](gpu_prefill_attention_matrix.csv)按 32/4 头、d128 执行因果 GQA。SDPA 选定后仅计一次，QK、掩码、Softmax 和 PV 只作诊断。KVExport 只测本地物化，B 路径传输及 ATT 本地写分别处理。实际 SDPA 后端须在目标卡确认。

## 6. Decode 算子测量

输出 16 含首个 Prefill 预测，正常 Decode 共 15 步。每步 GPU 投影长度 1，行数 B，按相同形状去重。512 或 2048 加当前步的历史长度由原 ATT 负责，末步分别 527、2063。Q、增量 KV、输出转换、O、MoE、当前 Token logits 和贪心采样均需实测。无逐步 GPU 时延，未用历史整步值填充。

## 7. Hot Expert GEMM/GEMV 测量

[专家矩阵](gpu_expert_gemm_matrix.csv)包含单任务 Gate、Up、SiLU×Up、Down 和全 SwiGLU，两路 2048→768 后回到 2048。组件与整专家互斥计费。Decode 采样 1 至 8 范围，Prefill 覆盖 1、2、4、8、16、32、64、128、256、512、1024、2048、4096、8192、16384 及独立留出点。不等行数多专家使用常规串行实现做功能诊断。不得按均匀分配折算总时延。各行数的真实耗时目前都未知。

## 8. LLMSimulator GPU 模型复用情况

{text('previous_stage_audit.md')}

[特征表](llmsimulator_calibration_comparison.csv)记录逐点 FLOP 和理想字节数，保留目标时间空列。没有以理论峰值替代实际吞吐。

## 9. GPU 性能模型及独立误差验证

{model}

## 10. GPU-PIM 通信路径

{path}

## 11. 通信参数及证据等级

{link}

{rates}

[带宽预算](communication_bandwidth_budget.csv)与[实际测量表](communication_latency_measurements.csv)明确分离。没有新增 CALIBRATED 参数。对齐与逻辑字节由形状推导，角色和端口来自架构，控制包、时延倍率和 GPU 队列仅用于敏感性测试。

## 12. 多 Stack 通信资源

{multi}

见[资源表](multi_stack_resource_map.json)、[事件对照](multi_stack_interface_tests.json)及[消息检查](endpoint_message_checks.csv)。

## 13. Prefill 冷专家路径准入

{text('prefill_execution_path_decision.md')}

[原始执行记录](p2_execution_trace.json)包含 75,497,472 MAC 对应的任务和内部操作记录，[独立核验](prefill_pim_multitoken_validation.json)记录 150,994,944 B 本地权重流量。数值对照最大绝对差为 {get('prefill_pim_multitoken_validation.json')['max_abs']:.3g}。该差异仅针对合成 CPU 算例。PREFILL_COLD_EXPERT_EXECUTION = BLOCKED。

## 14. GPU 工作区及容量重新核验

**尚不能确定真实 GPU 峰值是否越界。** [生命周期清单](tensor_lifetime_inventory.csv)按十个阻塞阶段记录左闭右开区间。保留 B-2 的双隐藏态、QKV、路由 logits、末位 logits 共 311,050,240 B 已分配池。显式增加归一化、RoPE、Attention 输出、路由概率与索引、重排、专家中间量、FP32 结果与合并、转换及收发暂存。Top-8 按全部任务的张量上界预留，收发各按 8 个最大消息预留。专家激活与 FP32 返回并存是保守包络。原目录仍占尾页。CUDA 预留、库工作区与不可见临时张量保持未知。

按存活期重用一块页化临时区，固定区间先到先放。独立案例不叠加。逐段检查存活重叠、16 KiB 对齐、Bank 上界与尾页元数据。只使用原 Normal 剩余空间，ATT 和 EXP 不变。三个面积场景的 Normal Bank 上界相同。

{bud}

K6 Prefill 的逻辑峰值 2,554,069,504 B，额外活跃页峰值 2,419,884,032 B，布局碎片 276,824,064 B。新增 2,696,708,096 B，总工作区 3,007,758,336 B。原 Normal 可分配 51,489,275,904 B，已用 46,882,521,088 B，新增后剩余 **1,910,046,720 B**。目录新增 57,728 B 位于预留尾页。真实占用须按同一轮测量再核验，不能将单点最大值或 CUDA reserved 直接相加。

额外全位置 logits 加全位置归一化输出需要 5,045,747,712 B，原池仍保留，全部 3,072 个 Normal Bank 用尽后在 S5.C15.P1.R0.G3.B3 之后短缺 **438,992,896 B**，拒绝该压力案例。[地址段](scratch_segments.csv) · [逐 Bank](updated_normal_banks.csv) · [逐 Die 和栈](updated_normal_rollup.csv) · [容量判定](updated_capacity_validation.json)

## 15. 时间计费与访存去重

{text('gpu_memory_accounting_modes.md')}

[时间责任](updated_latency_ownership_matrix.csv)与[访存责任](updated_memory_accounting_matrix.csv)配合[算子冲突单测](gpu_dram_double_counting_tests.json)和[链路冲突单测](communication_double_counting_tests.json)。去重检查仅验证软件契约，实际耦合路径尚无测量。

## 16. 原有模块回归与保护

[独立回归](regression_results.json)重跑原两轮各 230 项测试、ATT 六组、EXP 三组、58,953 个 Mock 控制流事件，B-0、1A、1B 和 B-2 分别复核 18、33、27、66 个确定性文件。[保护检查](protection_check.json)确认原 Git 状态、历史文件与源码快照一致。适配器测试中发现无输入同步探针会误入专家形状判断，已限定插值只处理单专家序列并全表复验。

在本批次目录执行 bash reproduce.sh 将在同一工程创建新批次。依赖原虚拟环境、历史输入、编译链和系统 Poppler。运行 sha256sum -c artifact_checksums.sha256 核验文件。GPU 采集另用独立脚本，仅在明确指定 CUDA 时运行，不会由复跑入口自动发起。

## 17. 当前限制及剩余缺口

见[缺失参数](missing_parameters_updated.csv)。尚需目标 GPU 测量、独立验证、真实显存生存期、物理链路和跨栈仲裁、精度转换、代表性画像、实际 Prefill 分发与任务信用。没有使用评估路由改变身份。商业封装与两个 PIM 候选审批状态均未改变。

[图件总览](figures/overview.png)由各 PDF 渲染。图 2 至 6 展示数据可用性和待测覆盖，无法绘制真实延迟、预测散点或误差分布。图 8 仅含架构敏感性模拟。

{figs}

## 18. SYS-EXP-00B-4 准入结论

{matrix}

仅可准备独立的路由采集协议，见[更新要求](router_trace_requirements_updated.md)。没有开始 B-4。

## 19. SYS-EXP-00C 待集成项目

1. 在指定 GPU 上执行两种精度的独立测量，审查内核、缓存、频率与干扰后建表。以留出点报告误差。
2. 确定端点权限、线格式、命令与完成协议，落实多栈共享控制器约束、PU 本地可见性、刷新和时钟联动。Mode A 下继续排除重复访存。
3. 优先用真实多 Token 输入复核 P2 队列、FIFO、归位与 Weighted Combine，并用实测暂存峰值重验原地址。若仍不满足，保留阻塞。
4. 在独立画像和评估输入准备完毕后重验静态部署。正式性能准入继续关闭。未冻结 Hetero-PIM-Base-v1，未启动 PIPE-EXP 或任何额外调度研究。
""")
