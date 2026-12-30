from common2 import *
import platform
def tab(keys,values):
    return '\n'.join('| '+' | '.join(map(str,x))+' |' for x in [keys,['---']*len(keys),*values])
def table(file,header,content):
    csvout(file,[dict(zip(header.split(),r.split('|'),strict=True)) for r in content.strip().splitlines()])
def fmt(n):return f'{int(n):,}'
def snapshots():
    snapshots={f.name:sha(f) for f in (o/'before').iterdir()}
    assert snapshots=={f.name:sha(f) for f in (o/'after').iterdir()}
    save('protection_check.json',dict(status='PASS',snapshots=snapshots,head=(o/'before/head').read_text().strip(),historical_checksums=['00','B0','1A','1B'],untracked_preserved=(o/'before/status').read_text().splitlines(),scope='git status, tracked diff, research files, historical sys-exp files, legacy manifests'))
    core={x.split()[1]:x.split()[0] for x in (j/'core.sha256').read_text().splitlines()}
    assert all(sha(o/k)==sha(Path(os.environ['COMPARE_02'])/k)==v for k,v in core.items())
    save('replay_comparison.json',dict(status='PASS',matches=len(core),sha256=core,reference='independent clean compute' if o.name=='run01' else 'run01'))
    assert len(core)==66
    save('experiment_manifest.json',dict(stage='SYS-EXP-00B-2',batch=o.name,git_head=get('protection_check.json')['head'],python=platform.python_version(),input_manifest='hardware_baseline_manifest.json',core_matches=len(core),source_sha256=sha(o/'source.sha256'),entry_point='bash reproduce.sh',primary='reference',placement='REAL_DECODE_GATE_PILOT_ONLY',synthetic='SYNTHETIC_W2 separate',frozen=False,performance=False,weight_values_loaded=False,static_only=True))
snapshots()
real=get('classification_validation.json')
assert real['zeros']==2265 and real['cold_choices']==0 and real['tied_layers']==48
kv=get('kv_capacity_validation.json')
dist=get('dispatch_validation_results.json')
assert dist['tasks']==29952 and dist['summary']['REAL_DECODE_GATE_PILOT']['cold']==0
assert get('regression_results.json')['status']==get('cross_checks.json')['status']=='PASS'
assert get('synthetic_validation.json')['cold_selections']==15111
assert get('multi_stack_interface_validation.json')['MULTI_STACK_ADDRESS_MAPPING']=='VALIDATED'
checks="""A01|完整张量清单|18867 个唯一标识|full_model_tensor_inventory.csv
A02|层内专家身份|48×128|full_model_expert_inventory.csv
A03|字节守恒|61064245248 B，逐张量区间重建|model_parameter_validation.json
A04|形状和精度|2 B，仅存储口径|model_parameter_validation.json
B01|真实画像来源审计|仅 Decode 小样本，代表性另列|profiling_dataset_manifest.json
B02|集合隔离|448 对请求|profile_isolation_validation.json
B03|固定分类|每层 96 和 32|classification_by_layer.csv
B04|确定性|反序与独立复跑相同|replay_comparison.json
B05|零频并列|2265 个零频，48 层并列|expert_frequency_ranking.csv
C01|冷专家归属|96 切片各 16|cold_expert_placement.csv
C02|原版 E3|384 组，另有非零合成对照|expert_ecg_mapping.csv
C03|三矩阵分片|18432 段|expert_weight_fragment_mapping.csv
C04|局部上界|三场景逐 Bank|exp_bank_capacity_report.csv
C05|重叠检查|逐段双向映射|address_alias_validation.json
C06|切片拒绝|25 个居民超 24 槽|exp_placement_validation.json
D01|非专家权重|435 个张量|normal_weight_mapping.csv
D02|热专家|4608 个单栈专家|hot_expert_placement.csv
D03|工作区|42 段，按页预留|runtime_workspace_budget.csv
D04|地址容量|3072 个 Normal Bank|normal_bank_capacity_report.csv
E01|Batch 1|K1 和 K2|kv_capacity_validation.json
E02|Batch 4|K3 和 K4|kv_capacity_validation.json
E03|Batch 8|K5 和 K6|kv_capacity_validation.json
E04|追加与排空|两种长度各 15 次，单上下文|att_api_lifecycle.json
E05|隔离|各案例独立，1248 个上下文|kv_context_mapping.csv
E06|描述符|131072 B 允许，再加 1 B 拒绝|kv_capacity_validation.json
E07|容量边界|含 14528 与 14529|kv_capacity_validation.json
F01|六栈编码|6144 个唯一 Bank|stack_resource_registry.json
F02|跨栈隔离|反编码与区间无重叠|address_alias_validation.json
F03|静态分发|真实门控与合成逻辑任务守恒|dispatch_validation_results.json
F04|跨栈限制|6144 个远端地址禁止计时|address_alias_validation.json
F05|资源绑定|六次独立栈内探针|stack_probes.json
G01|保守场景|同一身份与数据地址，六案例|placement_robustness_results.csv
G02|参考场景|六案例|placement_robustness_results.csv
G03|乐观场景|同一身份与数据地址，六案例|placement_robustness_results.csv
G04|五栈负例|三场景拒绝|five_stack_negative.json
G05|单 ECG 溢出|第七槽各场景 1536 个成员 Bank 拒绝|cross_checks.json
H01|ATT 回归|原 API 与数值样例|regression/legacy/b0/regression_results.json
H02|EXP 回归|三组任务结果不变|regression/legacy/b0/regression_results.json
H03|SYS 控制流|58953 个 Mock 事件|regression_results.json
H04|1A 与 1B|确定性文件 33 与 27|regression_results.json
H05|研究文件保护|前后快照及历史清单|protection_check.json"""
matrix=[]
for line in checks.splitlines():
    i,title,scope,path=line.split('|')
    assert (o/path).stat().st_size>0
    matrix.append(dict(id=i,test=title,status='PASS',scope=scope,evidence=path))
assert len(matrix)==len({x['id'] for x in matrix})==41
csvout('experiment_status.csv',matrix)
table('extended_status.csv','id status scope',"""REAL_PROFILE|BLOCKED|代表性画像缺失，REAL_PROFILE_BLOCKED
PREFILL_COLD_EXPERT_EXECUTION|BLOCKED|没有合法已验证执行路径
MULTI_STACK_TIMING_EXECUTION|NOT_VALIDATED|仅串行独立域
REAL_KERNEL_DISPATCH|NOT_VALIDATED|门控推导
FULL_MODEL_NUMERICS|NOT_VALIDATED|未加载参数
END_TO_END|BLOCKED|设备和链路未标定""")
gates="""Full Model Tensor Inventory|GO|全部形状及字节守恒
Real Profiling Dataset|CONDITIONAL_GO|限独立真实 Decode pilot，正式画像 REAL_PROFILE_BLOCKED
Profile/Evaluation Isolation|GO|仅已核验的来源与本地请求
Static Hot/Cold Classification|CONDITIONAL_GO|规则通过，样本边界全为零频并列
Synthetic Placement|GO|W2 独立功能对照
Real Expert Placement|CONDITIONAL_GO|小样本身份与地址可复核，未确认真实冷激活
Normal DRAM Placement|GO|限声明工作区和参考地址表
Exp-DRAM Placement|GO|原 E3，限已检验静态映射
Att-DRAM KV Placement|GO|六案例容量和单上下文 API
Multi-Stack Address Mapping|GO|命名空间与独立域绑定
Multi-Stack Timing Execution|NO_GO|无联合执行与跨栈时序
Capacity Legality|GO|限 1B 模型、工作区与静态数据
Router Dispatch Interface|GO|仅逻辑任务、权重与依赖
Prefill Cold Expert Execution|NO_GO|两种路径均缺执行证据
SYS-EXP-00B-3 Readiness|CONDITIONAL_GO|仅可独立标定 GPU 和链路，尚未启动
Formal End-to-End Performance|NO_GO|画像、真实分发、Prefill、跨栈与标定未闭合"""
gates=[x.split('|') for x in gates.splitlines()]
save('integration_readiness_updated.json',dict(decision='CONDITIONAL_GO',status={k:v for k,v,_ in gates},scope={k:r for k,_,r in gates},REAL_PROFILE='REAL_PROFILE_BLOCKED',MULTI_STACK_ADDRESS_MAPPING='VALIDATED',MULTI_STACK_TIMING_EXECUTION='NOT_VALIDATED',PREFILL_COLD_EXPERT_EXECUTION='BLOCKED',formal_real_placement='NO_GO',frozen=False,next_stage_started=False))
missing=rows(z/'missing_parameters_updated.csv')
for x in missing:
    if x['parameter']=='profile independence':x.update(current_status='PARTIAL',existing_evidence='pilot vs kv_b* 448 对无交叉',missing_evidence='正式同分布独立划分和来源证明',impact='仅限本地样本',recommended_resolution='先按语料来源划分并封存评估集')
    if x['parameter']=='hot/cold partition':x.update(existing_evidence='pilot 96/32 与 E3 全地址表',missing_evidence='独立代表性画像与边界稳定性',impact='REAL_PROFILE_BLOCKED',recommended_resolution='按 router_trace_requirements.md 补采')
    if x['parameter']=='KV lifecycle and runtime':x.update(existing_evidence='静态六案例，两个单上下文各 15 步，版本回读',missing_evidence='并存上下文切换和实测峰值',impact='未验证全流程')
    if x['parameter']=='stack count and die mix':x.update(existing_evidence='六栈 4/2/2 参考，五栈拒绝')
    if x['parameter']=='tensor index and precision':x.update(existing_evidence='18867 个张量地址及字节核对')
for extra in ['fabric timing|multi-stack|BLOCKED|栈内独立诊断|互连拓扑、队列、仲裁、时钟和同步|联合时序不可用|system|实测共享资源并闭环回放','workspace peak|Normal|MISSING|固定四类缓冲区|真实临时区、运行库和路由反排|可用余量可能下降|evaluation|测量峰值和生存期后按 Bank 重验']:
    missing.append(dict(zip(missing[0],extra.split('|'),strict=True)))
csvout('missing_parameters_updated.csv',missing)
for kind,content in [('gpu',"""QKV|M×2048 → M×(4096+512+512)
O|M×4096 → M×2048
Prefill Attention|GQA 32/4 d128 causal，B×L
Router|M×2048 → M×128，FP32 softmax Top8 归一化
Hot Expert|每专家 m×2048 → 两路 m×768 → m×2048，m=1/4/8/32/128/512/2048，分组与单独
Normalization|RMSNorm 2048 和 Q/K 128
Weighted Combine|M×8×2048，含重排和反排分项
LM Head|B×2048 → B×151936
Launch|空 kernel、事件栅栏与真实调用"""),('communication',"""GPU → ATT|Q 每层每请求 8192 B，K/V 2048 B 每位置，含 Prefill 写入
ATT → GPU|每请求每层 8192 B 输出和可见性确认
GPU → EXP|每请求每专家 4096 B 输入加命令及元数据
EXP → GPU|每专家 4096 B 返回、完成通知与反排
Normal ↔ GPU|读写分测，32 B 至 16 MiB，包含跨 Bank 热权重
EXP → GPU weights|先验证访问许可，再测 3 MiB 单矩阵与 9 MiB 整专家
Stack ↔ Stack|先确认拓扑，逐方向 32 B 至 16 MiB，单流与争用""")]:
    records=[]
    for line in content.splitlines():
        op,size=line.split('|')
        records.append(dict(operation=op,shape_or_bytes=size,sweep='B=1,4,8 L=512,2048 M=B or B×L; 2 B activations',environment='目标 GPU、驱动、库、精度和频率固定' if kind=='gpu' else '合法目标接口、拓扑、时钟和方向已确认',method='预热，至少 30 次重复，设备事件和主机同步分开，保留原始样本',metrics='p50/p95、显存流量、缓存、峰值工作区、误差' if kind=='gpu' else '启动、有效带宽、排队、栅栏、可见性、共享链路 p50/p95',status='NOT_VALIDATED'))
    csvout(kind+'_calibration_requirements.csv',records)
audit="""[输入哈希清单](hardware_baseline_manifest.json)覆盖 00 预检、B-0、1A、1B 报告和配置、资源、地址、容量、准入及缺口。00 留下未签核的硬件候选和 Mock 控制流，B-0 选择事件引擎加内存后端，1A 提供单栈统一资源域，1B 对有限供给和容量给出 CONDITIONAL_GO。本轮使用 [静态配置](static_placement_hardware_config.yaml) 和 1A 单栈模板，拓扑中的 stack_id=0 是局部编号，外层使用 0 到 5。

Architecture B 使用 SYS_EXP_EventEngine 接口和 AttAcc 修改的 Ramulator2 HBM3-PIM。每栈含 4 个 Normal、2 个 ATT、2 个 EXP 存储 Die，另有 Base Logic。每栈 16 通道，每通道 2 个 PC，每 PC 2 个 Rank，每切片 4 组各 4 个 Bank。每 Die 原始 2 GiB。reference 使用每 Bank 分别 16,760,832、14,876,672、15,302,656 B 的可分配上界。保留 1B 的 S0、BG 授予、部分 Lane 发射和带宽约束。保守、乐观仅用于本轮容量敏感性，旧时序回归只用于确认原结果。

六栈是研究用架构假设，尚未指定商业封装。面积损失来自归一化估算。GPU 与外链仍为 Mock，硬件审批状态不变。"""
doc('previous_stage_audit.md','# 前期证据和配置继承\n\n'+audit)
inventory=rows(o/'full_model_tensor_inventory.csv')
cat=defaultdict(list)
for x in inventory:cat[x['component']].append(x)
modeltext="""依据仓库 configs/qwen3_30b_a3b.yaml 和 1B 分类汇总独立展开。Qwen3-30B-A3B 采用 48 层，隐藏维 2,048，GQA 32/4，头维 128，每层 128 个路由专家，Top-8，无共享专家，SwiGLU 中间维 768，词表 151,936。Embedding 与 LM Head 分开计数。标称参数量经过取整，展开后共 30,532,122,624 个元素。

"""+tab(['组件','形状','个数','总字节'],[(k,x[0]['shape'],fmt(len(x)),fmt(sum(int(t['weight_bytes']) for t in x))) for k,x in cat.items()])+"""

[张量表](full_model_tensor_inventory.csv)含 18,867 行。[专家表](full_model_expert_inventory.csv)使用层号与专家号的复合键，6,144 组各 9,437,184 B，合计 57,982,058,496 B。非专家为 3,082,186,752 B，总计 **61,064,245,248 B**。全部分片按张量内偏移拼接复核。官方 BF16 与模拟 FP16 每元素均占两字节。本轮验证形状、字节和地址，未加载权重数值，精度转换和全模型数值一致性未验证。"""
doc('model_weight_inventory_report.md','# 模型权重清单核对\n\n'+modeltext)
trace="""真实数据来自 Qwen3-30B-A3B，revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39，BF16，Transformers 4.53.2。采集脚本 qwen3_router.py 在 Decode 的 gate 输出上做 FP32 softmax、Top-8 和归一化。token_id 字段保存请求 ID，step 为 0 至 7。按请求和步构造逻辑 Token 标识，原词表 ID 和生成文本未保存。固定批次贪心，无 EOS 提前退出。Prefill 整段填充调用没有门控记录，含首个预测共 9 次预测，无另记的 Terminal Probe。现有文件无法证明实际进入专家内核的排列和反排。

按来源选择 [pilot_8x8](profiling_dataset_manifest.json) 全部 8 个短提示和各自 8 步作有限画像，输入 13 至 24 Token。将 5 组同模板长上下文 kv_b* 的 56 个请求整体[留出](evaluation_dataset_manifest.json)，本轮只核对其路由文件哈希，不读取选择内容。对 448 对跨集合请求检查请求号、规范化文本相等或包含关系与词级 5-gram，均无重合。没有切开请求。此检查覆盖本地可见样本，外部语料来源和目标分布代表性仍未知。小样本与留出集长度分布不同，均不匹配本轮完整矩阵。"""
doc('router_trace_audit.md','# Trace 来源和边界\n\n'+trace)
classify="""每层 64 个 Token 步、512 次选择。激活频率等于计数除以 512，单 Token 命中比例除以 64。按计数降序和 Expert ID 升序固定排序，每层前 96 为 HOT、后 32 为 COLD。反向输入重排和独立重建一致。全模型 4,608 热、1,536 冷，身份互斥且无遗漏。分类不修改 Router 输出，不做动态更新。

[排名](expert_frequency_ranking.csv)显示 2,265 个层内专家从未被选中。48 层的第 96、97 名均为零频并列，冷集合身份受 ID 规则决定。冷专家占身份的 25%，但在该画像内为 0/24,576 次选择，不能外推激活占比或负载。**REAL_PROFILE_BLOCKED**。当前清单只证明可由这些真实门控记录构造确定的物理地址，不能据此批准代表性真实部署。

[独立合成对照](synthetic_validation.json)使用原 W2 发生器，每层 1,024 个 Top-8 输入，种子 1042 加层号。15,111 次冷选择用于检验非零频率下的原 E3。synthetic_ 前缀文件另存全量身份、冷热地址、目录和分片。它们替换主案例，复用相同 KV 预留规则，二者不同时驻留。"""
doc('static_classification_report.md','# 固定分类与适用范围\n\n'+classify)
dispatch="""[接口定义](router_dispatch_schema.json)和 [Python 入口](source/dispatch.py)接受同请求、逻辑 Token、层、步的 8 条记录。每条保留 expert_id 和 router_weight。检查层、专家、Top-K 唯一性、有限非负权重与归一化。目录按复合键查找，热项返回 GPU 和 Normal 权重所在栈、Die 与切片列表，冷项返回 Exp-DRAM 位置及 ECG。每个地址包括起点、有效字节、张量内偏移、名称。所有任务依赖该 Token 的 Router 和隐藏状态，Weighted Combine 按输入顺序等待 8 个输出，原样传递权重。

[逐组守恒](routing_conservation_report.csv)与[完整输出](dispatch_witness.jsonl)覆盖 3,744 组、29,952 个逻辑任务。真实门控 3,072 组只用于画像内接口自检。合成固定用例 288 组含重复和不同专家、全热、全冷、混合、跨栈与 48 个 Prefill 阻塞样例。合成 W2 另取每层前 8 组，共 384 组，其中 110 组混合。非法层、专家、权重、步号、缺项、重复和空地址均拒绝。测试源栈 0 只是路由夹具，remote 计数不能解释为实际 GPU 流量。未下发硬件。

复用时从原研究仓库执行，设置与 [复跑脚本](reproduce.sh) 相同的 S、P、Z、U、O、J，O 指向现有批次，将 J 加入 PYTHONPATH。调用 Dispatcher().dispatch(choices, origin, phase)，origin 表示源栈，phase 为 Decode 或 Prefill。结果中 path_status 仅表示逻辑限制，所有路径均未赋予跨设备时延。"""
doc('static_router_dispatch_interface.md','# 静态路由接口\n\n'+dispatch)
prefill="""**PREFILL_COLD_EXPERT_EXECUTION = BLOCKED**。逻辑目标仍为 Exp-DRAM，产生依赖不授予执行许可。需证明至少一条合法路径。其一是 GPU 获准读取 EXP 权重，并给出地址可见性、搬运粒度、同步、带宽和暂存实测。其二是原 Exp-DRAM 接口在真实 Prefill 多 Token 输入下完成队列、回压、结果反排、权重合并和数值核对。均需记录共享资源及峰值占用。不得隐式复制、免费读取或绕过现有容量上限。"""
doc('prefill_execution_requirements.md','# Prefill 冷专家\n\n'+prefill)
doc('router_trace_requirements.md',"""# 后续独立采集要求

1. 锁定模型和 tokenizer revision、精度、框架、种子、模板与数据许可。先按原始文档、模板族和请求分组，去重并封存评估集。另建与目标长度及任务类型匹配的独立画像，用画像内部的独立分组复查排名、零频数、96/97 分界和冷成员稳定性。研究者在查看评估路由前确认样本充分性标准。
2. 分别记录批次 1、4、8 和真实输入 512、2048 的六个组合。输出含首 Token 共 16 个，保留全部有效 Prefill 位置及后续 15 个 Decode 步。逐请求保存 padding mask、位置、chunk 起止、EOS 和终止规则，Terminal Probe 若有需单列。不能以 Decode 或合成路由替换 Prefill。
3. 逐层保存原始 request ID、真实 Token ID、逻辑序号、阶段、层号、8 个不同的 Expert ID、原始权重及选中顺序。关联实际内核入口、重排、丢弃、返回和反排键。当前无共享专家。逐有效位置核对 48 层、Top-8、权重归一和分发守恒。
4. 归档清单、采集脚本与文件哈希、异常样本和拆分依据。只允许画像参与分类与 E3，封存静态表后才可独立评估。本轮没有启动新采集。""")
budget=rows(o/'full_model_capacity_budget.csv')
ref={x['kind']:x for x in budget if x['scenario']=='reference' and x['case']=='K6'}
robust={x['scenario']:x for x in rows(o/'placement_robustness_results.csv') if x['case']=='K6'}
bound={x['scenario']:x['T'] for x in kv['boundary'] if x['batch']==8 and x['accepted']}
def case_row(x):return [x['case'],x['batch'],x['prompt'],x['positions'],x['contexts']]+[fmt(x[k]) for k in ['logical_B','allocated_B','descriptor_B']]
def figure(i,title):return f'[{title}](figures/fig_{i:02}.png) · [PDF](figures/fig_{i:02}.pdf) · [SVG](figures/fig_{i:02}.svg)'
titles=['六栈架构','权重部署','逐层冷热身份','激活分布','ECG 映射','容量分解','逐栈占用','逐 Bank 热图','KV 页分布','合成分发','场景余量']
figs='\n'.join(f'{i}. '+figure(i,title) for i,title in enumerate(titles,1))
devnotes='首批开发时修正了工作区逻辑字节与页化字节混用、B1B 对照程序的模块搜索路径、描述符实时读数、Batch 1 位置上限判据及清单路径规范化。首轮对照的导入错误保留在 logs/regress.log。修复后重做对照并完成独立全流程计算。' if o.name=='run01' else '本批在独立目录重建，按 run01 的核心文件清单核验。'
doc('SYS-EXP-00B-2_report.md',f"""# SYS-EXP-00B-2｜全模型静态专家分类与物理数据部署

**结论为 CONDITIONAL_GO。** 六栈参考架构下全模型静态地址与声明的工作区可以共同容纳。正式真实画像、Prefill 冷专家执行和联合时序仍缺证据。

## 1. 实验摘要

本批 {o.name} 将 1B 的匿名容量见证落实到张量和层内专家。主表依据真实 Decode 小样本，另有一套独立合成对照。三个场景各六组均通过本地容量检查。最大测试案例实际分配 63,013,814,272 B。原始权重数值未载入。

[41 项实验](experiment_status.csv)在各自声明的检查范围内通过，包括来源审计、功能负例和历史回归。[额外限制](extended_status.csv)单独记录。真实小样本中全冷及混合路由缺失，不能把测试通过解释为完整推理准入。请结合[准入表](integration_readiness_updated.json)阅读。

## 2. 参考硬件配置

{audit}

## 3. 完整模型权重清单

{modeltext}

## 4. 真实画像可用性及数据隔离

{trace}

详见[隔离核验](profile_isolation_validation.json)及[后续采集要求](router_trace_requirements.md)。

## 5. 基础静态 Hot/Cold 分类

{classify}

[固定规则](static_classification_config.yaml)和[身份表](hot_cold_classification.csv)仅用于本轮静态部署。主表来源为 pilot_8x8。

## 6. Exp-DRAM 专家部署

12 个 EXP Die 共 96 个切片、384 个 ECG、1,536 个 Worker。将各层冷专家按 ID 升序均分，依次使用全局 EXP 列表第 2l 和 2l+1 个切片，各驻留 16 个专家。单层两切片位于同栈，未人为制造冷专家跨栈负载。

[冷专家表](cold_expert_placement.csv)记录 1,536 个身份和 14,495,514,624 B。每个专家占同一 ECG 四个成员 Bank。Layout B 将 Gate 和 Up 各切为 192 行，Down 切为 512 行，各片 786,432 B，每个成员合计 2,359,296 B。三矩阵共[18,432 段](expert_weight_fragment_mapping.csv)。基址与槽位取自原 Residency。每居民目录 112 B 记在该 ECG 首 Bank 末尾预留区，12 个 64 位指针加 16 B 标识，共 172,032 B。[目录表](expert_directory.csv)按场景分别列出尾区起点。

## 7. E3 原有机制继承

保持 Balanced、G4、Layout B、L32 和原 Gate/Up/Down 流水。对每个 16 人组将全局 ID 映射至局部序号，按画像逐步过滤并保留空选择，复用原 statistics、assign('E3',4,6,…) 和 Residency。E3 采用原频率目标，配对权重系数为零，保留原并列次序和交换流程。未改算法或重新选择阈值。

[实际分组](expert_ecg_mapping.csv)显示主表每 ECG 驻留 4 个，最大 6 个，总槽位 2,304。主画像频率全部为零时由原并列逻辑决定分配。另见[合成非零对照](synthetic_ecg_control.csv)。每个 ECG 的容量按四个 Bank 共同可用槽计，不能将四份残余拼成一槽。

## 8. Normal DRAM 权重部署

[热专家](hot_expert_placement.csv)在层内按 ID 排序，序号对 6 取余确定栈，每栈每层 16 个。三矩阵保持同栈，在 Bank 边界切分。非专家张量和工作区按页顺序分为六段，再在每栈 512 个 Bank 内按页配额顺序装填。跨段通过 tensor_offset_B 恢复逻辑连续性。GPU 读取路径尚未标定。

[权重映射](normal_weight_mapping.csv)有 18,462 段，热专家 43,486,543,872 B，非专家 3,082,186,752 B。[工作区](runtime_workspace_budget.csv)按 B8、输入 2048 预留双隐藏态、QKV、路由 logits 和末位置词表 logits，共 311,046,144 B，页化 311,050,240 B，42 段。权重和工作区合计填充 2,744,320 B。每段另按 32 B 目录记录计入尾页，合计 592,128 B。各栈有独立物理片段，不隐含副本。该工作区沿用有限预算，运行库、额外中间激活与通信暂存的实际峰值仍需标定。

## 9. Att-DRAM KV Cache 部署

12 个 ATT Die 共 96 个切片、1,536 个 Bank。输出 16 含 Prefill 生成的首 Token。按请求号乘 48 加层号得到序号，对 96 取余选切片，商选上下文区。每个上下文调用同规格原 Layout D 和 Extended-M6 的单请求页表模板，对每个 Bank 平移基址，保持头与块归属。每头 32 个位置占 16 KiB，每活跃 Bank 的记录按 block_first + 2i 对应第 i 页。各案例互斥。

{tab(['案例','B','输入','KV 位置','上下文','逻辑 B','页化 B','描述符 B'],map(case_row,kv['cases']))}

[上下文表](kv_context_mapping.csv)和[区间表](kv_cache_placement.csv)逐案例验证 1,248 个上下文。每上下文描述符为 408 + 64 × ceil(T/32) B，限每切片 131,072 B，K6 最忙切片 18,272 B。[实测 API](att_api_lifecycle.json)在两种起始长度分别执行 15 次 Append、Attention、Release。累计旁路 245,760 B，末次排空，追加结果与静态峰值页表一致。原 1B [持久化回归](regression/limited_persistence.json)检查 K 写、V 排空与读回版本。切换上下文前需排空共享 VTB，未复制 VTB，未验证多上下文联合执行或全量 KV 数值。

## 10. 六栈地址空间

[物理区间](physical_address_mapping.csv)包含 46,920 段。选择 ALL 与一个 K 案例，采用左闭右开字节区间。系统地址为栈号乘 2³⁴ 加栈内地址。低 34 位依次为通道 4、PC 1、Rank 1、BG 2、Bank 2、行 14、列 5、字节 5 位。Die 由 1A 表查得。每 Bank 16 MiB 的编码跨度包含空洞，只有可分配上界以内的数据段允许请求。描述符、尾页目录另表记账。

[资源注册表](stack_resource_registry.json)标识 96 个控制器和 CA 域、192 个 PC 数据与 TSV 域，栈内沿用共享关系。逐 Bank 校验编解码、最后合法请求和越界请求。对 K6 每个有数据的 Bank 取一处实际地址，六次独立初始化原 1B 域，每次 512 次 Normal 和 128 次 ATT 写后读、256 次 EXP 读，共 9,216 个请求，排空后无未完成项。详见[探针](stack_probes.json)。

**MULTI_STACK_ADDRESS_MAPPING = VALIDATED**。**MULTI_STACK_TIMING_EXECUTION = NOT_VALIDATED**。域串行重置，不形成六栈共享时钟。跨栈返回 BLOCKED_UNCALIBRATED，延迟留空，不累计任何虚构带宽。

## 11. 全模型容量预算

下表为 reference 的 K6，单位 B。

{tab(['范围','原始','有效','可分配','已分配','剩余'],[[k]+[fmt(ref[k][f]) for f in ['raw_B','effective_B','usable_B','allocated_B','free_B']] for k in kinds+['ALL']])}

从原始容量扣除 5,102,370,816 B 模型行损失得到有效容量，再扣除 31,457,280 B 页对齐损失和 100,663,296 B 固定尾页。尾页内元数据共 764,160 B，不二次扣减。分配量包含权重、逻辑工作区、KV 与 16,113,664 B 填充。描述符 1,754,112 B 单列在切片 SRAM，Bank 行不重复摊销。EXP 剩余中有 1,761,607,680 B 不足整槽。ATT 非活跃 Bank 和不同角色的剩余容量均不可任意调剂。

[全局预算](full_model_capacity_budget.csv)与[逐栈](per_stack_capacity_report.csv)、[逐 Die](per_die_capacity_report.csv)、[逐切片](per_slice_capacity_report.csv)、[逐 ECG](per_ecg_capacity_report.csv)、[逐 Bank](per_bank_capacity_report.csv)均经汇总反查。ECG 只汇总 EXP。Bank 级共有 110,592 条场景记录。

## 12. Router 任务分发接口

{dispatch}

## 13. 容量合法性及边界实验

[KV 边界](kv_capacity_validation.json)中 reference 的 Batch 1、4、8 分别允许 40,960、29,056、14,528 个位置。Batch 1 先触及模型上限。Batch 8 每切片四个上下文，最忙 Bank 为 4 × 227 × 16,384 = 14,876,672 B。增加一个位置后需要 14,942,208 B，拒绝。独立描述符预算检查允许 131,072 B，超 1 B 拒绝。这些是容量边界。

[原 E3](exp_placement_validation.json)拒绝第 25 个切片居民。三个场景下逐 ECG 全部成员 Bank 均允许完整第六槽、拒绝第七槽。[五栈](five_stack_negative.json)只有 80 个 EXP 切片，固定分类下 Normal 短缺 3,974,791,168 B，1B 的 prompt_workspace 下界 1,957 也高于上界 1,920。没有改变比例或添加副本。

## 14. 三种硬件场景鲁棒性

[18 组验证](placement_robustness_results.csv)复用同一份身份和数据段，按各场景上界定位目录。下面给出 K6 各角色最紧 Bank 余量。

{tab(['场景','Normal B','ATT B','EXP B','B8 位置上限','结果'],[[sc]+[fmt(robust[sc][k+'_min_free_B']) for k in kinds]+[fmt(bound[sc]),robust[sc]['result']] for sc in ['conservative','reference','optimistic']])}

[图表总览](figures/overview.png)由实际 PDF 栅格化生成。

{figs}

## 15. 原有模块回归

[回归汇总](regression_results.json)记录两轮各 230 项原始测试，ATT 六个样例、EXP 三个样例和 58,953 个 Mock 控制流事件。独立重建后，B-0 的 18 个、1A 的 33 个、1B 的 27 个确定性产物分别与历史一致。[保护检查](protection_check.json)核对 Git HEAD、状态、差异和文件摘要，保留原有未跟踪目录与审批状态。

{devnotes} [独立对照](replay_comparison.json)中 66 个核心文件哈希一致。复现需同一工作区、历史批次、原虚拟环境、编译工具、原始 Trace 路径和系统 Poppler。当前批次目录执行 bash reproduce.sh 会创建新批次。执行 sha256sum -c artifact_checksums.sha256 核对本批文件。源码快照及摘要在 source/ 与 source.sha256。

## 16. 当前限制与缺失参数

{prefill}

[缺口清单](missing_parameters_updated.csv)保留物理面积、供给端口、Die 映射、GPU 临时区、内核实际分发和跨栈仲裁等未决项。[GPU 标定方案](gpu_calibration_requirements.csv)与[通信标定方案](communication_calibration_requirements.csv)仅定义后续测量，不含虚拟性能数据。需核实真实工作区生存期，任何新增暂存均须重验逐 Bank 上界。

## 17. SYS-EXP-00B-3 准入结论

{tab(['项目','判定','范围'],gates)}

建议研究者先确定独立画像的目标语料和稳定性判据，再决定 Prefill 冷专家可用路径及目标封装。现有小样本的 48 层分界均并列，无法支持正式冷热判断。两种执行路径和跨栈共享图都缺少足够证据。可独立准备 GPU 和链路标定，**本轮到此停止**。未启动 SYS-EXP-00B-3 或 PIPE-EXP，未冻结 Hetero-PIM-Base-v1。""")
