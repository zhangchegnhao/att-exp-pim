from base3 import *
source=[u/'SYS-EXP-00_precheck_report.md',b0/'SYS-EXP-00B-0_report.md',p/'SYS-EXP-00B-1A_report.md',z/'SYS-EXP-00B-1B_report.md',b0/'latency_ownership_matrix.csv',p/'updated_memory_accounting_matrix.csv',z/'heterogeneous_hardware_baseline.yaml',z/'hbm3_reference_die.yaml',u/'gpu_historical_checks.csv',Path(read(u/'baseline.yaml')['attention'])]
source.extend(o/n for n in 'SYS-EXP-00B-2_report.md static_placement_hardware_config.yaml full_model_tensor_inventory.csv full_model_expert_inventory.csv normal_weight_mapping.csv cold_expert_placement.csv kv_cache_placement.csv expert_directory.csv stack_resource_registry.json gpu_calibration_requirements.csv communication_calibration_requirements.csv prefill_execution_requirements.md router_trace_requirements.md integration_readiness_updated.json missing_parameters_updated.csv runtime_workspace_budget.csv normal_bank_capacity_report.csv kv_context_mapping.csv'.split())
source.extend(s/n for n in 'simulator/framework.py configs/mock.yaml hbm_domain/system_run.py hbm_domain/expert_port.py'.split())
source.extend(Path(n) for n in 'third_party/LLMSimulator/src/hardware/linear_impl.cpp third_party/LLMSimulator/src/hardware/attention_gen_impl.cpp third_party/LLMSimulator/src/hardware/attention_sum_impl.cpp third_party/attacc_simulator/src/devices.py third_party/attacc_simulator/src/config.py docs/expert_die_phase_b.md expert_die_sim/task_manager.py experiments/run_phase_b.py'.split())
assert read(source[9])['precision']['output']=='fp32'
assert conf['stacks']==6 and conf['per_stack']=={'Normal':4,'ATT':2,'EXP':2} and not conf['frozen']
assert read(o/'integration_readiness_updated.json')['status']['SYS-EXP-00B-3 Readiness']=='CONDITIONAL_GO'
ts=rows(o/'full_model_tensor_inventory.csv')
assert len(ts)==18867 and len(rows(o/'full_model_expert_inventory.csv'))==6144
assert len(rows(o/'expert_directory.csv'))==len(rows(o/'cold_expert_placement.csv'))==1536
shapes={'Q':[4096,2048],'K':[512,2048],'V':[512,2048],'O':[2048,4096],'router':[128,2048],'lm_head':[151936,2048],'Gate':[768,2048],'Up':[768,2048],'Down':[2048,768]}
for k,shape in shapes.items():assert {tuple(json.loads(x['shape'])) for x in ts if x['component']==k}=={tuple(shape)}
hist=[]
for r in rows(u/'gpu_historical_checks.csv'):
    path=Path(r['source']);f=path/'manifest.json'
    assert sha(f)==r['manifest_sha256'];m=read(f)
    for file,digest in m['outputs'].items():assert sha(path/file)==digest
    assert m['device']['name']==r['device'] and m['model']['revision']==r['revision'] and m['workload']['decode_steps']==8
    assert int(r['prefill_tokens']) not in (512,2048)
    hist.append(dict(case=r['case'],device=r['device'],revision=r['revision'],batch=r['batch_size'],input=r['prefill_tokens'],scope='CUDA whole prefill / decode step / attention module sum',dtype=m['model']['dtype'],source=str(f),operator_fit=False,status='MEASURED'))
    source.append(f)
assert len(hist)==5
out('historical_measurements_audit.csv',hist)
reg=read(o/'stack_resource_registry.json')['banks']
assert len(reg)==6144
summary=defaultdict(Counter)
for file in ['normal_weight_mapping','runtime_workspace_budget','kv_cache_placement','expert_weight_fragment_mapping']:
    for r in rows(o/(file+'.csv')):
        if r.get('case','K6')!='K6':continue
        a=int(r['start']);n=int(r['stop'])-a;b=reg[a//bank]
        assert b['bank_uid']==r['bank_uid'] and a%bank+n<=b['limit_offset']['reference']
        k=(b['stack_id'],r.get('role',b['kind']));summary[k]['segments']+=1;summary[k]['allocated_B']+=n
out('address_binding_audit.csv',[dict(stack=i,role=r,**v) for (i,r),v in sorted(summary.items())])
table('gpu_model_input_inventory.csv','item grade value source use',"""A800|MEASURED|5 aggregate runs|historical_measurements_audit.csv|platform candidate only
GPU costs|BLOCKED|no CUDA|gpu_environment_manifest.json|no kernel times
LLMSimulator|DERIVED|2mkn and ideal byte count|linear_impl.cpp|features only
AttAcc|ARCHITECTURAL_ASSUMPTION|max compute/memory, tile and utilization|devices.py|comparison only
GPUAdapter|MOCK|1 ns|configs/mock.yaml|functional tests only
weight dimensions|DERIVED|18867 tensors|full_model_tensor_inventory.csv|shape contract
allocator|MISSING|unknown|no matching capture|no admission""")
table('communication_input_inventory.csv','item grade value source use',"""MemoryAdapter|MOCK|1 ns setup/sync, 1 B/ns|configs/mock.yaml|excluded
channel|ARCHITECTURAL_ASSUMPTION|32 B burst / two clocks|hbm3_reference_die.yaml|candidate constraint
link service|SENSITIVITY_ONLY|one shared serialized interface|communication_scenarios.yaml|diagnostics
return format|DERIVED|ATT 16384 B, EXP 8192 B|ATT-06 precision and phase B plus system_run.py|wire accounting
stack bindings|DERIVED|6144 banks|stack_resource_registry.json|address routing
physical endpoints|MISSING|GPU control and completion|00B-2|no hardware claim
GPU reads EXP|BLOCKED|no permission|1A local port only|disabled""")
save('calibration_evidence_register.json',dict(inputs={str(f):sha(f) for f in source},levels={x:sum(r['grade']==x for file in ['gpu_model_input_inventory.csv','communication_input_inventory.csv'] for r in rows(h/file)) for x in 'MEASURED CALIBRATED DERIVED LITERATURE_BASED ARCHITECTURAL_ASSUMPTION SENSITIVITY_ONLY MOCK MISSING BLOCKED'.split()},scope='Local sources, no calibrated PIM path or matched GPU measurements'))
save('gpu_compute_reference.yaml',dict(candidate=m['device'],historical_software=m['software'],status='CONDITIONAL_GO',actual_target_access='BLOCKED',precision=['BF16','FP16'],applicable='same model revision, aggregate provenance only'))
save('target_system_assumptions.yaml',dict(architecture='B',engine=conf['engine'],backend=conf['backend'],stacks=6,per_stack=conf['per_stack'],profile='pilot only, 96/32',precision='FP16 PIM inputs, FP32 PIM outputs',physical_package=None,original_scenarios=conf['scenarios'],dynamic=False,frozen=False))
doc('previous_stage_audit.md',"""# 输入审计

00 的 GPUAdapter.execute(op,shape) 仅接受作用域内的正时长，MemoryAdapter.transfer 将片段向上对齐后按份数收费。B-0 采用 Architecture B。1A 的 system_run.py 按前驱阻塞，GPU 的 unit 固定 1 ns，外链 32 B 对齐、1 B/ns、建立及同步各 1 ns。这些 Mock 只用于回归。1B 保留部分 Lane 发射、S0/L32 和容量上限。B-2 的 K6 映射已按栈复核，地址绑定与实际访存次数分别记录。pilot 身份只做功能验证。

LLMSimulator 的 linear_impl.cpp 以 2mkn 和 (mk+kn+mn)×元素字节为特征，计算与内存时间取大值。可切换理想流量或 Ramulator。attention_sum_impl 和 attention_gen_impl 提供阶段边界，未提供目标 GQA 内核标定。AttAcc devices.py 的 GPU 分块、利用率和最大瓶颈模型及 PIM 半接口带宽公式均未验证为本系统的物理链路。历史 A100 名称出现在模拟器样例。五组 A800 记录的清单和载荷已重新验哈希。其区间含显存影响，Attention 模块嵌套于整体，未分离设备通信，不能拆作逐算子标签。""")
doc('gpu_reference_selection_report.md',"""# 参考平台

优先使用单卡 NVIDIA A800-SXM4-80GB 做后续算子测量。它有同一模型 revision 的五组 BF16 历史记录，PyTorch 2.7.1+cu126、CUDA 12.6、Transformers 4.53.2。实测输入 4095、8191、16383，批次 8 或 16，固定八步 Decode，预热一次。当前目标设备不可用。更换硬件、精度或实现需重新建表。普通显存的缓存与带宽影响保留在完整算子中，无法据此确认六栈异构封装下的时延。""")
