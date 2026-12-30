from common02 import *
def run():
 func=j('functional_execution_validation_v2');comm=j('communication_closure');gpu=j('gpu_timing_closure_readiness');cap=j('endpoint_capacity_closure')
 assert all(j(x)['status']=='PASS' for x in ['joint_fixture','communication_runtime_tests','precision_conversion_tests','negative_runtime_tests','native_six_stack_dispatch','multi_stack_timing_validation','detailed_fast_equivalence_tests'])
 assert func['logical']=='PASS' and cap['decision']==comm['decision']==gpu['decision']=='NO_GO'
 stages=[];metrics=[];resources=[];blocked=[]
 def add(code,work,reason,ev):
  blocked.append(dict(id=code,required_by=work,evidence=ev,blocking_reason=reason))
 add('E','EXP','原子广播和本地回收已核实。分片写 I0、BG0 槽位与外部 ACK 保持缺少端口和仲裁证明','exp_endpoint_capacity_validation.json')
 add('A','ATT','外部写入口、跨 Context 的 Q 持有、输出槽延迟回收和控制头未绑定','att_endpoint_capacity_validation.json')
 add('C','通信','缺真实消费与确认时刻、CA 和刷新争用反馈及链路标定','communication_closure.json')
 add('G','GPU','七类算子仍有 1304 键无值，v2 缺新留出误差','gpu_timing_closure_readiness.json')
 add('W','系统容量','库内部工作区高水位未实测，压力场景仅为聚合敏感性','runtime_capacity_validation_v2.json')
 add('T','系统计时','端点准入失败，缺失时延未赋值。L2 至 L5 不能启动','full_system_timing_validation_v2.json')
 add('N','论文','数值验证仅限局部和合成，计时模型与外部链路未独立验证','numeric_validation_evidence_register.json')
 write('remaining_gaps_v2.csv',blocked)
 stages.append(dict(level='L1',local='PASS',full='BLOCKED',mode='DETAILED_MODE',scope='run01 joint_fixture retested with one-credit admission and original Link. A1 native writes plus separate packet tests. Not new endpoint sign-off.'))
 for level,target in [('L2','single layer Prefill and Decode'),('L3','K1-00'),('L4','K2-00 through K6-00'),('L5','expanded batches')]:
  stages.append(dict(level=level,target=target,status='BLOCKED',reason='E A C G' if level=='L2' else 'preceding level blocked + E A C G'))
 for r in func['batches']:
  assert r['missing_gpu_calls']>0
  x=dict(batch=r['batch'],stage='L3' if r['batch']=='K1-00' else 'L4',status='BLOCKED',GPU='SYMBOLIC_TIMING',missing_gpu_calls=r['missing_gpu_calls'],reasons='E A C G')
  metrics.append(dict(**x,TTFT_ns=None,TPOT_ns=None,decode_ns=None,end_to_end_ns=None,throughput=None))
  resources.append(dict(**x,GPU_ns=None,ATT_ns=None,EXP_ns=None,communication_ns=None,queue_ns=None,utilization=None))
 write('baseline_timing_results_v2.csv',metrics);write('baseline_resource_statistics_v2.csv',resources)
 save('full_system_timing_validation_v2.json',dict(decision='NO_GO',executed_full_batches=[],complete_batch_count=0,levels=stages,partial='PARTIAL_KNOWN_TIMING for local diagnostics only',gpu='SYMBOLIC_TIMING',missing_means_zero=False,default='DETAILED_MODE',admission='preflight before any complete timed layer'))
 reasons={'EXP_ENDPOINT_CAPACITY_CLOSURE':'E','ATT_ENDPOINT_CAPACITY_CLOSURE':'A','FULL_SYSTEM_FUNCTIONAL_EXECUTION':'E A','FAST_SIMULATION_READINESS':'only local equivalence cases','FULL_SYSTEM_CONDITIONAL_TIMING_EXECUTION':'E A C G T','FUNCTIONAL_BASE_FREEZE':'E A','CONDITIONAL_TIMING_BASE_FREEZE':'E A C G T','FORMAL_PERFORMANCE_READINESS':'E A C G W T N','PIPE_EXP_IMPLEMENTATION_READINESS':'functional and timing base missing'}
 grades={k:dict(decision=j('fast_mode_readiness')['decision'] if k.startswith('FAST_') else 'NO_GO',reason=v) for k,v in reasons.items()}
 save('acceptance_v2.json',grades)
 for name,p in [('functional_freeze','FUNCTIONAL_BASE_FREEZE'),('conditional_timing_freeze','CONDITIONAL_TIMING_BASE_FREEZE'),('formal_performance','FORMAL_PERFORMANCE_READINESS')]:
  save(name+'_readiness_v2.json',dict(**grades[p],functional_protocol=func['logical'],physical=cap['decision'],complete_timing_batches=0,scope='No functional freeze without physical correctness. Mixed arithmetic numerical equivalence is not a functional gate.'))
if __name__=='__main__':run()
