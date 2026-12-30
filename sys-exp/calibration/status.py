from base3 import *
def snapshot(name):return {f.name:sha(f) for f in (h/name).iterdir()}
assert snapshot('before')==snapshot('after')
save('protection_check.json',dict(status='PASS',scope='original repo and previous sys-exp files, git state, old manifest checks',head=(h/'before/head').read_text().strip(),hashes=snapshot('before'),preserved=(h/'before/status').read_text().splitlines()))
assert (h/'logs/rebuild.log').read_text().strip()=='PASS 66'
reg=get('rebuild/regression_results.json')
assert reg['status']=='PASS'
save('regression_results.json',dict(**reg,B2_equal=66,source='rebuild/regression_results.json'))
for file in ['gpu_benchmark_correctness','communication_model_validation','multi_stack_interface_tests','shared_link_validation','gpu_dram_double_counting_tests','communication_double_counting_tests','prefill_pim_multitoken_validation']:
    assert get(file+'.json')['status']=='PASS'
assert get('updated_capacity_validation.json')['all_base_fit']
assert not get('gpu_environment_manifest.json')['cuda_available'] and (h/'gpu_measurement_raw.jsonl').stat().st_size==0
status="""GPU 参考平台确定|CONDITIONAL_GO|A800 历史同模型，当前无法测量
GPU 算子真实测量|NO_GO|无匹配 CUDA 样本
GPU 性能模型|NO_GO|模型接口可用，训练表为空
GPU 性能模型独立验证|NO_GO|无实测留出标签
LLMSimulator 模型复用|CONDITIONAL_GO|复用形状与工作量公式
GPU-Normal DRAM 路径|CONDITIONAL_GO|端口 0 独立读探针，GPU 侧未标定
GPU-Att-DRAM 通信模型|CONDITIONAL_GO|仅架构敏感性与字节验证
GPU-Exp-DRAM 通信模型|CONDITIONAL_GO|仅 D/E 候选端点，禁用 F
多 Stack 通信接口|GO|仅接口、资源和因果
完整多 Stack 联合时序|NO_GO|尚无联合 DRAM 状态驱动
Prefill Cold Expert Execution|NO_GO|P2 合成功能通过，真实路径缺证据
GPU 工作区容量|CONDITIONAL_GO|声明的张量包络可放置，实测峰值未知
时间去重机制|GO|责任表与冲突拒绝单测
SYS-EXP-00B-4 准入|CONDITIONAL_GO|限真实路由采集准备
正式端到端性能模拟|NO_GO|设备、路由、执行路径和联合时序均未闭合"""
g=[x.split('|') for x in status.splitlines()]
save('integration_readiness_updated.json',dict(decision='CONDITIONAL_GO',status={k:v for k,v,r in g},scope={k:r for k,v,r in g},PREFILL_COLD_EXPERT_EXECUTION='BLOCKED',MULTI_STACK_TIMING_EXECUTION='NOT_VALIDATED',REAL_PROFILE='REAL_PROFILE_BLOCKED',formal_calibration='BLOCKED',frozen=False,started_next_stage=False))
table('experiment_status.csv','id test status evidence_type evidence',"""A01|可见设备和软件探测|PASS|AUDIT|gpu_environment_manifest.json
A02|五组历史记录哈希与适用性|PASS|HISTORICAL|historical_measurements_audit.csv
A03|形状与源码界面|PASS|AUDIT|calibration_evidence_register.json
B01|770 点全形状及缩小功能|PASS|CPU|gpu_benchmark_correctness.json
B02|基础 GPU 算子事件|BLOCKED|REAL_GPU|gpu_operator_measurements.csv
B03|Host Launch 和同步探针|BLOCKED|REAL_GPU|communication_latency_measurements.csv
C01|不等任务与单专家功能|PASS|CPU|gpu_benchmark_correctness.json
C02|GEMV 与 GEMM 实测|BLOCKED|REAL_GPU|gpu_expert_gemm_matrix.csv
C03|目标卡原生 grouped GEMM|NOT_VALIDATED|REAL_GPU|gpu_environment_manifest.json
D01|因果 GQA 分解对照|PASS|CPU|gpu_benchmark_correctness.json
D02|SDPA 和组件事件|BLOCKED|REAL_GPU|gpu_prefill_attention_matrix.csv
E01|模型拟合|BLOCKED|CALIBRATION|gpu_operator_latency_model.json
E02|独立误差|BLOCKED|CALIBRATION|gpu_model_validation.csv
E03|插值边界和空表拒绝|PASS|UNIT|source/accounting.py
F01|Normal 端口及地址|PASS|SIMULATOR|prefill_gpu_access_validation.json
F02|方向、字节和对齐|PASS|DERIVED|communication_payloads.csv
F03|真实设备内复制|BLOCKED|REAL_GPU|communication_latency_measurements.csv
G01|120 个方向、长度与场景组合|PASS|SENSITIVITY_ONLY|communication_latency_sensitivity.csv
G02|共享端口与准入|PASS|SENSITIVITY_ONLY|shared_link_validation.json
G03|真实 PIM 链路|BLOCKED|PHYSICAL|communication_transfer_model.json
H01|双栈和六栈事件对照|PASS|SIMULATOR|multi_stack_interface_tests.json
H02|六栈 DRAM 联合执行|NOT_VALIDATED|SIMULATOR|multi_stack_resource_map.json
I01|P1 直访合法性|BLOCKED|SIMULATOR|prefill_gpu_access_validation.json
I02|P2 多 Token 与还原|PASS|SYNTHETIC|prefill_pim_multitoken_validation.json
I03|真实 Prefill 闭环|BLOCKED|PHYSICAL|prefill_execution_readiness.json
I04|权重 FIFO 满等待触发|NOT_VALIDATED|SIMULATOR|prefill_pim_multitoken_validation.json
J01|十二组生命周期和地址|PASS|DERIVED|updated_runtime_workspace_budget.csv
J02|全位置 logits 拒绝|PASS|DERIVED|updated_capacity_validation.json
J03|CUDA 分配器与库峰值|BLOCKED|REAL_GPU|gpu_workspace_measurements.csv
K01|计算与 DRAM 去重|PASS|UNIT|gpu_dram_double_counting_tests.json
K02|通信去重|PASS|UNIT|communication_double_counting_tests.json
L01|原 ATT EXP 与 1A 1B|PASS|REGRESSION|regression_results.json
L02|既有 Mock 控制流|PASS|MOCK|rebuild/regression_results.json
L03|重建 B2 核心文件|PASS|REGRESSION|logs/rebuild.log
L04|前后保护快照|PASS|AUDIT|protection_check.json""")
counts=defaultdict(Counter)
for r in rows(h/'experiment_status.csv'):counts[r['evidence_type']][r['status']]+=1
save('experiment_counts.json',dict(by_grade=counts,overall=Counter(r['status'] for r in rows(h/'experiment_status.csv'))))
missing=rows(o/'missing_parameters_updated.csv')
for r in missing:
    msg={'EXP weight read or prefill support':'六次原端口拒绝，P2 仅合成多 Token','GPU operator tables':'A800 五组整段已核对，当前无 CUDA，770 点待测','external path costs':'三组单共享口敏感性，尚无物理标定','workspace peak':'K6 条件预留 3007758336 B，实际峰值未知','fabric timing':'双栈和六栈 FIFO 诊断，缺各域联合 DRAM 时钟','GPU split':'选 Mode A，未获得 GPU 请求驱动的 Mode B'}.get(r['parameter'])
    if msg:r['existing_evidence']=msg
for line in ['Endpoint precision|ATT and EXP returns|BLOCKED|FP32 端点|GPU 转换时延和精度|不能按半量回传|system|测转换与合并','P2 task credits|Prefill|BLOCKED|16 任务外层窗口|端到端有限深度、FIFO 满等待和信用回传|无法验证持续接收|system|按原设备接口测量']:
    missing.append(dict(zip(missing[0],line.split('|'),strict=True)))
out('missing_parameters_updated.csv',missing)
doc('router_trace_requirements_updated.md',(o/'router_trace_requirements.md').read_text()+"""
## 与本轮接口的衔接

另记每个专家在当前层的实际行数、任务提交序号、ECG 与目标栈、原始 Top-8 权重、归位序号、有效掩码、输入输出精度、转换位置、尾部及重试。核对激活、描述符和物理重复字节，分别关联设备完成与结果可见。禁止将独立时钟下的时间戳直接相减。画像与评估分开，禁止将旧 pilot 或 P2 合成数据视作正式 Prefill。B-4 目前仅可做准备。""")
