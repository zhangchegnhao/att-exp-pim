from util_final import *
import re
def table(header,records):
 return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [header,['---']*len(header),*records])
def data(k):return rows(R/(k+'.csv'))
def get(k):return read(R/(k+'.json'))
def pct(x):return f'{float(x)*100:.3f}%' if x!='' else '未知'
act=data('cold_activation_statistics_verified');inv=data('cold_invocation_statistics_verified')
character="""每个有效 Token 在每层产生 8 个选择。冷激活比例按选择数加权，非空调用比例按批次、步骤、层、专家标识唯一的模块调用加权。每行的 Gate、Up、Down 矩阵量合计 9,437,184 FLOP，故等宽专家内部的 Token 任务与线性 FLOP 比例等于激活比例。未计激活函数、同步和供数延迟。身份占比恒为 25%，无法从中推出时间占比。

"""+table(['组','阶段','冷选择 / 总选择','冷激活','冷调用 / 总调用','调用比例','每 Token 层冷行'],[[a['case'],a['phase'],a['cold']+' / '+a['selections'],pct(a['cold_activation']),b['cold_calls']+' / '+b['calls'],pct(b['invocation_ratio']),f"{float(a['cold_per_token_layer']):.4f}"] for a,b in zip(act,inv,strict=True)])+"""

同一评估集还呈现明显的任务差异。以下按请求所属任务聚合实际行数，任务构成与长度有关，不能作因果解释。

"""+table(['阶段','任务','冷行','全部行','冷激活'],[[x['phase'],x['task_type'],x['cold'],x['total'],pct(x['ratio'])] for x in data('task_type_distribution')])+"""

384 个 ECG 的 Prefill 冷行范围为 952–55,645，Decode 为 0–304。此处 ECG 只统计本地冷专家。各级分布见[层](layer_workload_distribution.csv)、[ECG](physical_ecg_workload_distribution.csv)、[Slice](slice_task_distribution.csv)和[栈](stack_task_distribution.csv)。栈表中 hot 表示权重归属栈，执行端为 GPU。图 6 汇总两阶段，图 11 分阶段归一化。画像与评估集的绝对计数使用不同分母，未据此调整部署。"""
(R/'workload_characterization_report.md').write_text('# 独立评估集的真实专家负载\n\n'+character+'\n')
ready=get('integration_readiness_final')
assert sum(int(x['calls']) for x in data('gpu_latency_coverage_by_workload')[:4])==2377565
graph=get('full_model_dependency_validation')
assert graph['nodes']==2801960 and get('deterministic_reproduction')['matched']==135
report=f"""# SYS-EXP-00B-FINAL｜真实 GPU 数据导入、静态部署复核与工作负载集成验收

2026-12-29　·　{R.name}　·　Qwen3-30B-A3B　·　Architecture B

[19 项验收](acceptance.csv) · [实验矩阵](experiment_status.csv) · [分级准入](integration_readiness_final.json) · [缺口](missing_parameters_final.csv) · [图件总览](figures/overview.png) · [复现入口](reproduce.sh)

## 1. 实验摘要

**本阶段结论为 CONDITIONAL_GO。** 已完成 A100 原始数据导入、正式画像分类、原 E3 重部署与完整工作负载依赖验证。60 批独立评估数据共 129,292,800 行专家输入，全部可回溯到原 Top-8 槽位、权重和地址。原有两个后端已接受有限真实路由或上下文驱动的局部测试。

**00C 仅有条件允许开发。联合时序、正式性能与平台冻结均为 NO_GO。** 在严格阻塞基线上，2,377,565 次逻辑 GPU 操作中有 267,225 次欠缺匹配计时或接口条件。Prefill 冷专家仍缺完整队列、数值与通信证据。本轮没有计算端到端时长、加速比或吞吐提升。

A–S 共 26 条限定检查，20 PASS、3 BLOCKED、3 NOT_VALIDATED、0 FAIL。清点通过与对应硬件准入分别登记。

## 2. 实际数据路径与完整性

原始只读目录为 `{G}`。实际存在主归档、报告 ZIP、两份外部 SHA-256 清单、已展开目录和下载复核记录。先核对两份外部清单，再独立解压至 `{D}`。主归档 SHA-256 为 `{get('gpu_archive_checksum_validation')['external']['SYS-EXP-GPU-A100.tar.zst']}`。

归档根的 3,786 个内部条目通过校验，原包 reproduce.sh 无参离线复核通过。按 results 下 196 个批次的两阶段 Router 和 Dispatch 计，784 个分区共 4,945,574,252 B。评估入口的 240 个分区共 948,011,000 B，属于同一批数据，硬链接不重复计算。Parquet 使用原读取器每块最多 8,192 条，关联时只合并一个批次的一个阶段。画像导入器逐个小批读取。未重新采集。

[外部与内部校验](gpu_archive_checksum_validation.json) · [逐文件索引](gpu_archive_inventory.json) · [数据源](gpu_source_manifest.json) · [评估分区](evaluation_partitions.csv)

## 3. 历史成果与源码保护

仓库为 `{Path.cwd()}`，系统工程实际为同级 `{S}`。00A 对应已有的 SYS-EXP-00/audit-01 预检报告。已对照至 B-3 以及 GPU 根报告，路径和摘要哈希见[历史清单](historical_artifact_audit.json)。Git HEAD 为 `{get('protection_check')['head']}`。原有 5 个未跟踪 ATT 结果目录保持原状。研究仓库 10,053 个文件与既有系统及导出目录 7,322 个文件内容一致，另核对 Git 状态、差异和 6 份历史清单。保护范围见[文件清单](source_protection_manifest.json)。

新代码位于 `{S}/final_integration`，本批 [source](source/) 保存副本。只适配数据、逻辑依赖与诊断，未修改 ATT、EXP、原 E3、历史输出及评审状态。

## 4. 真实 GPU 环境

回传批次 a100-20261229T050532Z 使用 NVIDIA A100-SXM4-80GB 单卡，驱动 580.159.04，CUDA 13.2，PyTorch 2.13.0+cu132，Transformers 4.53.2。模型 revision 为 `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`，48 层，GQA 32/4，隐藏维 2,048，128 个专家，Top-8，无共享专家。主精度 BF16。FP16 只作独立测量或局部 PU 格式，A800 历史数据未进入性能表。运行机只进行 CPU 离线分析及架构模拟。[环境与时钟](a100_operator_measurement_manifest.json)

## 5. 真实专家画像导入

沿用包内 profile_importer.py、migration/00B-2/source.json 和经哈希核对的逐 Token 选择。PROFILE 1,024 请求，每请求 31 次 Decode，每层 31,744 Token、253,952 次选择，全模型 12,189,696 次。每层每个身份的计数均与迁移表相符。频率分母为本层选择数，token_fraction 分母为本层 Token 数。PROFILE_VALIDATION 64 请求与 EVALUATION 260 请求不参与排序与放置。重新检查请求编号及来源行交集为空，原包近重复审计保留。

按 (层,专家) 聚合 [频率](imported_expert_frequency.csv)，[共现矩阵](cooccurrence.npy) 为每层 128×128 对称计数，对角清零，每行和等于该专家激活次数的 7 倍。[逐层核验](profile_count_validation.json)和[来源哈希](imported_expert_cooccurrence_manifest.json)可追溯至 128 个训练分区。

## 6. Hot/Cold 分类复核

每层按次数降序、ID 升序，前 96 热、后 32 冷。原分类 SHA-256 为 `{get('classification_source_manifest')['original_sha256']}`，迁移表包含额外统计列，哈希为 `{sha(R/'hot_cold_classification_verified.csv')}`。6,144 个身份及名次全部相同。4,608 热、1,536 冷。与 pilot 相比，冷热各有 787 个身份换入，合计 1,574 个标签变化。

零频专家从 2,265 降至 114，无零频边界。按零起始层号，31 和 42 层的第 96/97 名分别同为 162 和 85 次。沿用 ID 次序。导出包 512 到 1,024 请求稳定性统计的 Jaccard 中位 0.93939、最低 0.88235，Spearman 中位 0.99867。它们描述当前采样分布，无法保证换语料稳定。[逐身份差异](old_new_classification_comparison.csv) · [分类证据](classification_identity_validation.json)

## 7. 原 E3 真实部署

Balanced G4、Layout B、L32。每层 32 个冷专家按 ID 分为两个 16 人组，每组一个切片。复用原 statistics、assign、Residency、make_mapping。96 组的频率和共现均逐项核对，原 E3 对共现项的系数为零。输入未省略，目标未改动。每组重复调用原算法并核对位置。

12 个 EXP Die、96 个切片、384 个 ECG、每 ECG 四 Bank。1 至 6 槽的 ECG 数依次为 1、8、89、206、52、28，超过六槽的负例被拒绝。画像冷选择 140,303 次，同 ECG 无序共现 3,905 对。新旧共同的 749 个冷身份中，703 个更换 ECG 或槽，46 个位置不变。[位置差异](placement_delta.csv) · [原算法](e3_algorithm_protection.json) · [真实输入](e3_profile_inputs.json) · [部署结果](e3_placement_validation.json)

## 8. 全模型权重部署

18,867 个张量，30,532,122,624 参数，双字节共 61,064,245,248 B。Normal 存 43,486,543,872 B 热权重与 3,082,186,752 B 非专家权重。EXP 存 14,495,514,624 B 冷权重。每个冷专家 3 矩阵 × 4 Bank × 786,432 B，共 18,432 个分片。目录项每专家 112 B。核对所有权重逻辑区间无洞、无复本，物理分片按页对齐。此处按模型形状保留地址，未装载权重数值。

[系统地址图](system_address_map.csv)采用半开区间。每次选择 ALL 静态段、一个 K 案例的 KV 和一个匹配阶段的 scratch 段，不能将互斥案例相加。栈步长 2³⁴ B，Bank 编码跨度 2²⁴ B，实际边界由三场景分别限制。尾页目录见 [EXP 目录](expert_directory.csv)、[Normal 映射](normal_weight_mapping.csv)与[暂存分段](workspace/scratch_segments.csv)。KV 描述符单列于切片 SRAM。

## 9. 逐 Bank 容量

沿用 6 栈、每栈 4 Normal / 2 ATT / 2 EXP。三种容量场景 × 6 组 × 两阶段 × 6,144 Bank 共 221,184 次核验。每个 Bank 同时检查静态分配、额外暂存、有效上界及 16 KiB 目录尾页，另检查 ECG、切片、Die 与栈汇总。原始静态表以 per_ 开头，含运行暂存的结果见[Bank](bank_capacity_validation.csv)、[Die](die_capacity_validation.csv)、[Stack](stack_capacity_validation.csv)。

以下是 K6 Prefill 的字节预算。

{table(['场景','域','可分配 B','已占 B','剩余 B'],[[x['scenario'],x['domain'],x['usable_B'],x['occupied_B'],x['remaining_B']] for x in data('domain_capacity_validation') if x['case']=='K6_Prefill'])}

参考场景有 1,803 个 Bank 已无剩余空间。总余量不能替代每个 Bank 的可放置性，也不能跨域挪用。K6 预留 384 个上下文、2,063 个位置，逻辑 KV 1,622,409,216 B，页化 1,635,778,560 B。切片描述符最高 18,272 B，限额 131,072 B。

## 10. A100 实测 GPU 性能模型

原矩阵 770 形状，两个缓存条件展开 1,540 项。扩展到 962 形状、1,924 项。原 gpu_data_importer.convert 复核基础矩阵，独立适配器保留扩展行。每项 20 次预热、100 次记录。核对 192,400 条原始样本、设备中位数与 P95、主机中位数和前后快照。1,920 项 CUDA 计时中，扣除 224 项留出与 40 项本地探针，得到 1,656 项非 local 训练表。4 项 SyncProbe 仅主机。steady 为主，128 MiB eviction_proxy 不保证实际逐出。时钟 1,215–1,410 MHz，86 项前后变化，614 项 P95 超过中位数 1.2 倍。

A 优先训练实测键，B 仅同设备、算子、阶段、精度、缓存、实现及形状族内相邻训练点插值，不外推。独立留出验证表的 B 模型 224 项 MAPE 6.8154%，P95 26.579%，最大 93.199%。C 模型 84 项分别为 37.12%、69.194%、70.07%，只作分析参考。已复算误差摘要，不能据此构造真实置信区间。[测量登记](gpu_latency_evidence_register.csv) · [误差限制](gpu_model_error_limits.json)

## 11. GPU 查表覆盖率

按真实分发生成严格阻塞的候选调用序列。形状键由阶段、算子、批次、长度、专家行数构成。同一专家核跨批次按行数合并。使用 BF16 steady，不混入缓存压力结果。以下为 7,826 个唯一键与 2,377,565 次逻辑调用。

{table(['状态','形状','调用','调用占比','行访问占比','矩阵 FLOP 占比','已知时延内占比'],[[x['status'],x['shapes'],x['calls'],*[pct(x[k]) for k in ['calls_share','token_visits_share','FLOPs_share','known_ns_share']]] for x in data('gpu_latency_coverage_by_workload')[:4]])}

行访问按每次操作的处理行累计，打包 Gather/Scatter 按 8m、末位读出按 B 计。矩阵量含 Linear、三专家矩阵和稠密 QK/PV，按 2 FLOP/MAC，不计索引及转换。最后一列只对可计算子集归一化。缺口集中在位置系数、路由掩码与排列、Top-8 权重的 BF16 舍入和合并前无损扩展，以及未批准的 ATT 与 EXP 输入转换。均未填延迟。

Prefill 热专家有 5,063 种行数，最大 13,247，265,876 次调用仅 13,003 次直接命中。Decode 为 1–8 行，923,479 次中 821,751 次命中，单行达 606,941 次。每次只查一个完整 SwiGLU，串行多专家保留各自次数。UnevenExperts 仅有特定向量，GroupedGate 只覆盖 Gate。SDPA 按融合 GQA 计，重排只匹配诊断核，KVExport 是本地复制。Decode ATT 与冷专家返回分别按 FP32 到 BF16 对应形状检查。末位 LM Head 只取 B 行。

**核形状匹配不保证框架实现等价。** 导出模型逐专家索引、乘权与 BF16 index_add，标定的打包 Gather、Scatter、FP32 WeightedCombine 是候选分解。ActualCombine 也只测一次打包操作。实际显式归一化与 F.rms_norm、GQA 展开和 Flash 后端需逐核对齐。图内保留整段 Prefill 最终归一化，末位置才执行 LM Head。未把诊断键自动批准为可执行命令。[逐形状证据](gpu_workload_shape_inventory.csv) · [各组覆盖率](gpu_latency_coverage_by_workload.csv) · [缺失项](gpu_unsupported_shapes.csv)

## 12. 真实 Prefill 与 Decode Trace

K1–K6 依次取 (1,512)、(1,2048)、(4,512)、(4,2048)、(8,512)、(8,2048)，每组 10 个批次。输出 16 含 Prefill 首预测，随后 15 步消费上一步生成值。贪心固定长度，EOS 记录后继续，全程无 padding 和 Terminal Probe。逐行核验请求、层、步骤、位置、长度和输入 ID。Prefill 15,974,400 条路由，Decode 187,200 条。[请求与输出 ID](workload_request_inventory.csv) · [输入区间及逐步消费](workload_token_inventory.csv) · [原始分区](evaluation_partitions.csv)

## 13. BF16 Router Weight 兼容性

真实权重由 FP32 Softmax、Top-K 及原生归一化后舍入 BF16，归档以 FP32 无损存储。复核有限、非负、低 16 位、Top-8 互异与权重和。按来源使用 0.006 和 1e-6 两档，原 FP32 测试仍严格。Dispatch 按位匹配，未再归一化。

{table(['数据集','阶段','行数','最大绝对偏差'],[[x[k] for k in ['split','phase','rows','max_error']] for x in data('weight_scope')])}

任务书给出的两个最大值均来自 PROFILE。单独评估集的更小最大值与全量统计一致。[精度负例](router_weight_compatibility_tests.json)

## 14. 实际 Expert Dispatch

每个非空模块调用按批次、阶段、步、层、原序号存入 calls.npy。逐行信息通过分区索引与原 trace_reader.expand 还原，列表位置表示专家输入行。检查每层 (Token,槽) 的双射、scatter 索引、请求字典、原权重、专家 ID、输入输出形状和逐请求计数。1,271,300 次调用的全部 129,292,800 行均有去向。[守恒核验](dispatch_conservation_validation.json)

热专家使用 [Normal 权重位置](hot_expert_placement.csv) 和 GPU，冷专家使用[新 E3 驻留表](cold_expert_placement.csv)中的栈、Die、Slice、ECG 与四 Bank。依赖图先热后冷，原派发序号保留为归位键。没有引入跨栈权重副本或 GPU 直读 EXP。这里计数的是逻辑任务。

## 15. 真实冷专家负载

{character}

## 16. ATT 与 EXP 局部后端验证

ATT-EXP-06、Layout D、Extended-M6 保持不变。按 K1-00 与 K2-00 的第 0 层首个 Decode，已分配提示 KV 后追加至 513 和 2,049。原 GQA 32/4 与 S0 闭环分别完成 130,717、505,967 个局部拍。68 和 260 个头块页对应物理映射，32,832 和 131,136 个本地访问均在范围内，VTB 各旁路 1,024 B，最终排空。另有 30 次单上下文生命周期检查。未模拟整段提示的链路写入、并发切换与恢复。[ATT 记录](att_real_workload_local_validation.json)

EXP 选栈 0、切片 3、层 0 的完整小调用，按实际专家输入行驱动 Gate/Up/Down。各组独立、组内同时可用。下面的局部拍不包含链路和系统排队。

{table(['批次','阶段','步','专家','ECG','行','局部拍'],[[x['group'][k] for k in ['batch_id','phase','decode_step','expert_id']]+[x['records'][0]['ecg_id'],x['group']['expert_token_count'],x['cycles']] for x in get('exp_real_workload_local_validation')['tests']])}

核对全部驻留地址、每行 4,718,592 MAC、294,912 次返回、256 B FIFO 限制和 Token 归位。P1 直接读仍被六栈原端口拒绝。P2 只通过以上有限场景。原外部 16 任务夹具拒绝超额，内部等待 deque 没有硬件深度证据。真实激活、权重和参考输出未随包提供。原合成 ATT 回归和 EXP CPU 布局对照见[数值证据](numeric_validation_evidence_register.json)。真实模型数值与完整 Prefill 路径仍未通过。

## 17. GPU 工作区容量

逐一配对 12 条普通运行、12 条 Hook 记录与差值表。K6 普通驻留 56.878 GiB，Prefill 分配和保留峰值 59.317 与 59.467 GiB，KV 为 1.500 GiB，Decode 为 1.511 GiB。Hook 增加 Prefill 峰值 161,135,616 B。可见激活、one-hot、路由权重、中间矩阵和合并缓冲见[实测证据](gpu_workspace_evidence_import.csv)。各张量峰值未必同时发生，库工作区无法独立归因。

复用 B-3 的固定池 311,050,240 B 和[互斥生命周期](runtime_tensor_lifetime_inventory.csv)，含通信暂存及 FP32 包络。K6 Prefill 临时区 2,696,708,096 B，总工作区 3,007,758,336 B，Normal 余量 1,910,046,720 B。未将整卡峰值复制到 Normal。若额外叠加峰值差及扣除驻留、末态 KV 后的残量，页化后还剩 741,457,920 B。此敏感性可重复覆盖原张量，只反映总量压力。全位置 logits 负例超 438,992,896 B。库、运行分配器和转换同时存活的真实峰值待证。[预算](updated_workspace_budget.csv) · [压力场景](workspace_capacity_sensitivity.csv)

## 18. GPU-only 参考限制

{table(['组','TTFT ms','TPOT ms','P95 ms','Token/s','分配峰值 B'],[[x['case']]+[f'{float(x[k]):.3f}' for k in ['ttft_ms','mean_tpot_ms','p95_token_ms','output_tokens_s']]+[x['peak_allocated_B']] for x in data('gpu_only_reference_imported')])}

**REFERENCE_ONLY。** K1 原值 9,042.770867 ms 是模型加载后首次未预热前向。保留原值，未用冒烟进程结果替换。其余每组也只有一批。输入已在 GPU，含主机提交、贪心选词与同步，不含分词、初始上传和输出回传。TPOT、P95 仅取后续 15 步。不可作为稳态论文基线。[原精度记录](gpu_only_reference_imported.csv)

## 19. Workload Adapter

[适配器](workload_adapter.py)的 Workload 类读取原 schema 和分区。以批次、步骤、层定位，完整图按批次和步骤即时构造。逻辑 SystemTask 包含 GPUOperatorTask、AttentionTask、ExpertTask、MemoryRequest、CommunicationTask 与 DependencyEdge。所有节点串行，先满足前驱再进入下一节点。960 张图、46,080 个层实例、2,801,960 个节点，另有 900 个采样到下一步 Embedding 的依赖。通过循环、缺失、身份与计数篡改负例。

[Prefill 样例](prefill_task_graph_sample.json)先融合注意力，再写 ATT KV。 [Decode 样例](decode_task_graph_sample.json)先追加 KV，再由 ATT 执行 GQA。两者均先 O、残差及归一化，再 Router、热专家、冷专家、归位、合并和残差。采样依赖末位 LM Head。图用于验证，未引入时钟或第二套调度器。

## 20. 时间归属与去重

只沿用 Mode A。GPU 整算子包含本地权重和中间访存，禁止叠加 Ramulator 的 Normal 访存、子核或重复主机墙钟。ATT、EXP 各记原闭环，含其本地供数和停顿。独立转换须另有匹配证据。通信按消息 UID 归属，资源等待由原 EventEngine 产生，命令、传输、完成和同步不得重复收费。复用了原 GPUModel、CommunicationAdapter 及事件引擎，独立测试了两个查表事件，未给完整图赋时。

[时间矩阵](updated_latency_ownership_matrix.csv) · [访存矩阵](updated_memory_accounting_matrix.csv) · [冲突拒绝](gpu_latency_double_counting_tests.json) · [通信核验](communication_accounting_validation.json)。120 项独立通信接口测试仅为 ARCHITECTURAL_ASSUMPTION 与 SENSITIVITY_ONLY。物理链路 NOT_VALIDATED。

## 21. 历史回归

原测试两轮各 15 + 203 + 12 = 230 项通过，6 个 ATT、3 个 EXP 案例和 58,953 个 Mock 事件仅用于历史回归。B-0、1A、1B、B-2 确定性子集分别匹配 18、33、27、66 份。B-3 的 CPU 算子、通信、共享、去重与合成多行诊断共 7 份结果一致。独立重建画像、E3、全模型地址、容量、Trace、GPU 表、覆盖率及图，共 135 份产物 SHA-256 相同，不包括图形编码与运行日志。[回归日志](regression_results.json) · [复验清单](deterministic_reproduction.json)

## 22. 剩余缺口

{table(['缺口','缺失证据','影响','需要新 GPU'],[[x['parameter'],x['missing_evidence'],x['impact'],x['new_GPU_needed']] for x in data('missing_parameters_final')])}

上述问题不阻止离线接口开发。除 GPU-only 重复基准只限制加速比外，其余均限制正式硬件或性能结论。建议研究者先明确 PU 线格式和参考实现，再确定多上下文、有限队列与物理链路证据标准。现有数据无法决定可接受的插值尾误差。未获批准前继续保留缺失项。

## 23. SYS-EXP-00C 准入

{table(['验收项','判定','边界','证据'],[[x['item'],x['status'],x['scope'],'[查看]('+x['evidence']+')'] for x in data('acceptance')])}

{table(['阶段','判定'],list(ready['stages'].items()))}

B-2 静态映射完成，运行容量附条件。B-3 算子数据导入完成，链路与覆盖仍有限。B-4 仅指真实工作负载输入及图接口的验收。**00C_IMPLEMENTATION_READINESS 为 CONDITIONAL_GO，00C_TIMING_EXECUTION_READINESS、FORMAL_END_TO_END_PERFORMANCE_READINESS、HETERO_PIM_BASE_FREEZE_READINESS 均为 NO_GO。**

## 24. 复现与交付说明

在本机本批目录执行 `bash reproduce.sh --verify` 仅验交付哈希。执行 `bash reproduce.sh` 在同级新建唯一 replay 目录和独立工作区，先验外部归档，再离线重建、两轮回归与重复检查。需要保留原仓库、本地历史依赖和归档，详见[输入环境](input_dependencies.json)。工作目录中的解压树用于按需回读，不在每个结果目录复制 Trace。直接使用适配器时，按输入环境设置 ARROW_SITE，并向 Workload(root, source) 传入本批目录和解压根。

本轮按顺序执行了脚本各阶段和独立复验。校验清单排除自身。以下图件均由本批结果生成。

{table(['图','题目','PDF','SVG','PNG'],[[i,n,*[f'[{ext}](figures/fig_{i:02}.{ext})' for ext in ('pdf','svg','png')]] for i,n in enumerate('数据导入 画像覆盖 身份变化 E3驻留 画像负载 评估负载 栈容量 查表覆盖 插值与缺口 冷激活 栈任务 工作区 层内依赖 准入'.split(),1)])}

本批到此停止。未启动 SYS-EXP-00C、PIPE-EXP、流水线或额外优化。Hetero-PIM-Base-v1 未冻结。
"""
assert len(re.findall('^## ',report,re.M))==24
for a in re.findall(r'\]\(([^)]+)\)',report):assert (R/a).exists(),a
(R/'SYS-EXP-00B-FINAL_report.md').write_text(report)
save('experiment_manifest.json',dict(experiment='SYS-EXP-00B-FINAL',run=R.name,source=get('gpu_source_manifest'),architecture='B',backend='AttAcc modified Ramulator2 HBM3-PIM',engine='SYS-EXP EventEngine',ATT='ATT-EXP-06 Layout D Extended-M6',EXP='Balanced G4 Layout B L32 E3',stacks=6,die_split=[4,2,2],hot_cold=[96,32],mode='A',status=Counter(x['status'] for x in data('experiment_status')),readiness=ready['stages'],figures=14,report_sections=24,scope='offline only, no GPU collection, no system performance result',code={p.name:sha(p) for p in sorted(F.iterdir()) if p.is_file()}))
