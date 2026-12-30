from cutil import *
def run():
 gpu=j('gpu_latency_coverage_final');cfg=conf('assumptions.yaml')
 tasks=j('task_conservation_report');ms=rows(Q/'baseline_communication_statistics.csv')
 batches=rows(Q/'functional_batches.csv');steps=j('functional_steps')
 scopes=[('six_stack',j('native_six_stack_dispatch')),('comm',j('communication_runtime_tests')),('exp',j('exp_prefill_execution_tests')),('barrier',j('native_append_barrier')),('joint',j('joint_fixture'))]+[(x['batch'],x) for x in j('att_context_switch_tests')['runs']]
 names=[];resource=[]
 for label,rec in scopes:
  ts=rec['timeline'];end=0;busy=Counter()
  for r in ts:
   assert r['start_ps']==end<r['end_ps']
   names.append((label,r['uid']));busy[r['device']]+=r['end_ps']-end;end=r['end_ps']
  assert sum(busy.values())==end
  for st,d in enumerate(rec.get('stats',rec.get('domains',[]))):
   assert not d['pending'] and d['accepted']==d['completed'] and not d['external_B']
   resource.append(dict(fixture=label,device='S'+str(st),span_ps=end,assigned_ps=busy['S'+str(st)],unassigned_ps=end-busy['S'+str(st)],refresh=d['refresh'],local_port_accum_ps=d['local_busy_ps'],internal_B=d['internal_B'],queue_peak=d['peak_per_channel'],scope='local diagnostic incl refresh; unassigned != physical idle'))
  for k in ['GPU','link']:resource.append(dict(fixture=label,device=k,span_ps=end,assigned_ps=busy[k],unassigned_ps=end-busy[k],scope='local diagnostic'))
 assert len(set(names))==len(names)
 assert 'useful_macs' in Path('expert_sim/computing_group.py').read_text()
 detailed=[]
 for f in ['native_exp_messages','native_att_messages']:
  for x in rows(Q/(f+'.csv')):
   values=lambda k:int(x[k+'_ps'])
   assert values('finish')-values('arrival')==sum(values(k) for k in ['setup','transfer','completion','sync','queue'])
   assert int(x['wire_B'])==int(x['logical_B'])+int(x['pad_B'])+int(x['meta_B'])
   detailed.append(x)
 assert sum(int(x['weight_B']) for x in rows(Q/'exp_large_dispatch_results.csv'))==j('exp_prefill_execution_tests')['domains'][0]['internal_B']
 write('baseline_resource_statistics.csv',resource)
 save('event_uid_conservation.json',dict(status='PASS',native_serial_events=len(names),unique=len(set(names)),namespace='fixture / event UID',functional_nodes=sum(x['nodes'] for x in steps),functional_namespace='batch,step,ordinal',ack=sum(int(x['acks']) for x in batches)))
 save('double_counting_validation.json',dict(status='PASS',serial_end_equals_sum=True,checked_fragments=len(detailed),native_external_B=0,Mode_A_only=True,critical_path='native duration includes memory, links include setup/ACK/sync; queue checked separately',GPU_medians='round once to ps for native fixtures, no host addition'))
 write('latency_ownership_matrix_final.csv',csvf('updated_latency_ownership_matrix')+[dict(event='QKV / cold cast and packing',owner='GPU explicit',excludes='link setup or local read'),dict(event='context drain',owner='ATT',excludes='second DRAM addition'),dict(event='message waiting',owner='blocking dependencies or shared port',excludes='second queue term')])
 write('memory_accounting_matrix_final.csv',csvf('updated_memory_accounting_matrix')+[dict(access='additional GPU temporaries',owner='Normal allocation only',physical_state='runtime_extra_segments.csv'),dict(access='endpoint window',owner='PIM endpoint',physical_state='backing not validated')])
 timing=[];breakdown=[];symbolic=[]
 for x in steps:
  s=x['step'];phase='Decode' if s else 'Prefill';b=x['batch']
  n=sum(x['unknown'].values());assert n
  row=dict(batch=b,step=s,phase=phase)
  for k,v in sorted(x['unknown'].items()):symbolic.append(dict(**row,parameter=k,calls=v))
  timing.append(dict(**row,status='PARTIAL_KNOWN_TIMING',GPU_known_ns=sum(x['known'].values()),unknown_GPU_calls=n,total='BLOCKED',TTFT='BLOCKED' if not s else 'N/A',TPOT='BLOCKED' if s else 'N/A',throughput='BLOCKED'))
  breakdown.append(dict(**row,**x['known'],unit='ns',scope='GPU work only',GPU_missing='symbolic_terms.csv',PIM='state-dependent original PU',link='scenario service only',queue='not timed',expression='G_known + sum(n_i*t_i) + pack + ATT(state) + EXP(state) + transfer + wait + control'))
 write('baseline_timing_results.csv',timing);write('baseline_time_breakdown.csv',breakdown);write('symbolic_terms.csv',symbolic)
 scenarios=[];sens=[]
 for b in batches:
  name=b['batch'];subset=[x for x in ms if x['batch']==name];fr=sum(int(x['fragments']) for x in subset);payload=sum(int(x['payload_B']) for x in subset)
  for scenario,c in conf('communication_scenarios.yaml').items():
   for h in cfg['wire']['header_sweep_B']:
    wire=payload+align(h,32)*fr;ps=c['tCK_ps']*((c['setup_ck']+c['completion_ck']+c['sync_ck'])*fr+wire//32*c['nBL']*c['service_multiplier'])
    scenarios.append(dict(batch=name,scenario=scenario,header_B=h,payload_B=payload,wire_B=wire,service_ps=ps,grade='SENSITIVITY_ONLY',scope='B-E serialized service incl control, 64B = analytical two bursts, excludes queues',end_to_end='BLOCKED'))
    sens.append(dict(scope=name,parameter='link '+scenario,value=h,unit='header B',effect=ps,metric='service ps'))
  gpuB=sum(x['known'].get('INTERPOLATED',0) for x in steps if x['batch']==name)
  for f in cfg['GPU']['interpolation_error_percent']:sens.append(dict(scope=name,parameter='interpolation',value=f,unit='percent',effect=gpuB*f/100,metric='plus/minus stress ns only, no confidence interval'))
 for d in cfg['queue']['sweep']:
  retries=sum(int(r['groups'])*((int(r['rows'])-1)//d) for r in rows(Q/'dispatch_size_distribution.csv'))
  if d==16:assert retries==sum(int(r['retried']) for r in batches)
  sens.append(dict(scope='6 batches',parameter='credit',value=d,unit='rows',effect=retries,metric='full window retries, projected'))
 for r in rows(Q/'runtime_capacity_scenarios.csv'):
  if r['case']=='K6_Prefill':sens.append(dict(scope=r['kind'],parameter='capacity '+r['scenario'],value=r['pressure_B'],unit='B',effect=r['margin_B'],metric='remaining B'))
 gaps=rows(Q/'remaining_gpu_timing_gaps.csv');count=Counter()
 for x in gaps:count[x['operator']]+=int(x['calls'])
 for op,n in sorted(count.items()):sens.append(dict(scope='all graphs',parameter=op,value='delta t',unit='ns per call',effect=n,metric='sum of work derivative for uniform perturbation'))
 write('conditional_performance_scenarios.csv',scenarios);write('baseline_parameter_sensitivity.csv',sens)
 save('performance_metric_evidence.json',dict(scope='PARTIAL_KNOWN_TIMING + SYMBOLIC_TIMING',end_to_end='BLOCKED',unknown=['TTFT','TPOT','throughput','end_to_end','idle','full native resource utilization'],source='GPU subset v2, local timing only, serialized scenario transfers',gpu_only='REFERENCE_ONLY, K1 cold start, no speedup',gpu_missing=count,original_MAC_guard='expert_sim/computing_group.py Task.complete, per-row useful_macs',mac_guard_sha=sha('expert_sim/computing_group.py')))
 write('future_gpu_measurement_requirements.csv',[dict(**x,environment='same A100-SXM4-80GB software stack and contiguous layout, 20 warmups, 100 CUDA events, separate cache states, retain raw timing/peak and dedicated holdout') for x in rows(Q/'gpu_latency_parameter_register.csv')])
 evidence=[('GPU lookup','MEASURED','gpu_latency_lookup_table_final.csv','steady A100 events only'),('GPU bracket','CALIBRATED','gpu_latency_resolution_report.csv','v1 Model B brackets'),('clock and addressing','DERIVED','global_clock_validation.json','integer ps'),('topology','ARCHITECTURAL_ASSUMPTION','hardware_resource_manifest.json','six 4:2:2'),('GPU to PIM','SENSITIVITY_ONLY','communication_scenarios.yaml','shared GPU'),('credit','ARCHITECTURAL_ASSUMPTION','assumptions.yaml','1,4,16'),('staging and headers','SENSITIVITY_ONLY','assumptions.yaml','16KiB,16/32/64 B'),('GPU gaps','MISSING','gpu_latency_parameter_register.csv','symbolic'),('runtime workspace','DERIVED','runtime_extra_segments.csv','reservation plus assumed one-hot'),('endpoint SRAM','MISSING','runtime_bank_capacity_validation.json','unallocated'),('numeric equivalence','MISSING','numeric_validation_evidence_register.json','real tensors')]
 write('parameter_evidence_register.csv',[dict(parameter=k,grade=g,source=s,scope=t) for k,g,s,t in evidence])
 missing=[('EXP endpoint','F/T/P','8448 B per slice vs 197632 B reserved at depth 16','account for descriptors, retained input/output and area, or verify existing storage ownership','physical + offline'),('ATT staging','F/T/P','16384 B streaming slot has no binding','bind to verified storage and check page consume + return','physical + offline'),('native coverage','T/P','local diagnostics only','replay original callbacks on complete batches after parameters close','offline'),('GPU shapes','T/P','253016 unresolved calls','measure listed shapes and page packing, indexing and control separately','GPU'),('communication','T/P','shared GPU upper bound only','validate endpoint flow control, arbitration, refresh and command overlap','hardware'),('numeric','P','real hidden tensors unavailable','compare BF16 reference, FP16 deployment and end outputs','GPU'),('workspaces','P','unobserved allocator/library peaks','track time-aligned allocator and workspace peaks','GPU'),('GPU validation','P','holdout reused for exact lookup','independent measurements and representative interpolation error','GPU'),('fair baseline','P only','K1 unheated, one per case','matched steady reference, repeated paired batches','GPU'),('Mode A','P','no GPU bank contention','identify required contention evidence for each claim','physical + offline')]
 write('remaining_gaps_final.csv',[dict(gap=k,blocks=b,evidence=e,resolution=r,method=m) for k,b,e,r,m in missing])
if __name__=='__main__':run()
