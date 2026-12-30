from system_runtime import *
def checkpoint(label,obj):
 dest=Q/'checkpoints';dest.mkdir(exist_ok=True)
 tmp=dest/(label+'.part');tmp.write_text(json.dumps(obj,sort_keys=True));tmp.replace(dest/(label+'.json'))
def run():
 for file in ['communication_runtime_tests','multi_stack_timing_validation','att_context_switch_tests','exp_prefill_execution_tests','regression_results','exp_backpressure_tests']:assert j(file)['status']=='PASS'
 r=Runtime();batches=[];stats=[];msg=[];mem=[];cases=[];results=[];dist=Counter()
 def replay(batch,layer=None):
  r.submit_workload(batch,layer);last=15 if layer is None else 1
  for s in range(last+1):
   z=r.step_graph(s)
   if layer is None:results.append(z)
   checkpoint(batch+('-layer' if layer is not None else ''),dict(last_complete_step=s,steps=r.steps,resume='restart independent batch to rebuild transient contexts',clock=None))
  for cid in list(r.ctx.live):r.release_context(cid,last)
  kv=r.ctx.report();B,L=r.B,r.L
  if layer is not None:
   assert kv['contexts']==1 and kv['appends']==1
   write('single_layer_events.csv',r.ledger);save('single_layer_validation.json',dict(status='PASS',scope='functional L6',steps=r.steps,kv=kv));return
  assert kv['contexts']==48*B and kv['appends']==kv['GQA']==720*B and kv['logical_KV_write_B']==B*(L+15)*48*2048
  assert sum(x['layers'] for x in r.steps.values())==768
  cases.append(dict(batch=batch,**kv))
  total=lambda k:sum(x.get(k,0) for x in r.steps.values())
  assert total('acks')==total('messages')==B*48*31+2*total('cold')
  for path in 'BCDE':
   n=r.paths[path,'fragments'];size=r.paths[path,'payload'];messages=r.paths[path,'messages']
   assert size==dict(B=B*48*(L*2048+15*10240),C=B*48*15*16384,D=total('cold')*4096,E=total('cold')*8192)[path]
   msg.append(dict(batch=batch,path=path,messages=messages,fragments=n,logical_B=size,payload_B=size,header_B=n*32,pad_B=0,wire_B=size+n*32))
  for st in range(6):mem.append(dict(batch=batch,stack=st,**{path+'_B':r.stacks[st,path] for path in 'BCDE'}))
  dist.update(r.cold)
  stats.append(dict(batch=batch,requests=B,input=B*L,outputs=B*16,steps=16,layers=768,**{k:total(k) for k in ['nodes','GPU','hot','cold','scattered','returned','messages','acks','retried']},max_group=max(r.cold),max_credit=max(x.get('peak',0) for x in r.steps.values()),scope='UNTIMED_TRACE'))
  print(stats[-1],flush=True)
 replay('K1-00',6)
 for case in ['K1','K3','K5','K2','K4','K6']:replay(case+'-00')
 write('functional_batches.csv',stats);write('baseline_communication_statistics.csv',msg);write('stack_traffic.csv',mem)
 write('dispatch_size_distribution.csv',[dict(rows=x,groups=y) for x,y in sorted(dist.items())])
 save('functional_steps.json',results)
 save('kv_lifecycle_validation.json',dict(status='PASS',scope='functional, drain barrier state only',cases=cases))
 save('att_context_capacity_validation.json',dict(status='PASS',cases=cases,max_contexts=max(x['contexts'] for x in cases),limit_per_slice_B=131072))
 save('att_context_state_schema.json',dict(key='batch, request_id, layer',fields=['length','step','state','slice','pages by head and block parity','descriptor range'],protocol=['allocate','prompt_visible','save','restore','append','RAW','GQA','drain','save','release after final sampling'],native='att_context_switch_tests.json'))
 save('prefill_cold_expert_readiness.json',dict(path='P2',F='disabled',functional='PASS',native_sample=j('exp_completion_conservation'),full_timing='BLOCKED',hardware_depth='NOT_VALIDATED'))
 # All batches: recheck dependencies and conservation without pretending to run the original PU for all.
 totals=Counter();shapes=Counter()
 for batch in r.w.batches:
  B,L=r.w.schema['protocol']['cases'][batch[:2]];t=Counter()
  for s in range(16):
   g=r.w.build_layer_task_graph(batch,s);r.validate_dependencies(g)
   t['graphs']+=1;t['nodes']+=len(g['nodes']);t['layers']+=48;t['decode' if s else 'prefill']+=48*B*(1 if s else L)
   for node in g['nodes']:
    if 'shape' in node:shapes[node['shape']]+=1
    if node['op'] in ('HotExpert','GateUpDown'):t[node['op']]+=node['rows'];t['calls']+=1
  assert t['HotExpert']+t['GateUpDown']==8*(t['prefill']+t['decode'])
  selected=batch.endswith('-00')
  if selected:
   a=next(x for x in stats if x['batch']==batch)
   assert [a[k] for k in ('nodes','hot','cold')]==[t[k] for k in ('nodes','HotExpert','GateUpDown')]
  t['requests']=B;totals.update(t)
  batches.append(dict(batch=batch,**t,dependencies='PASS',functional='PASS' if selected else 'NOT_VALIDATED',detailed_timing='BLOCKED'))
 assert shapes=={k:int(x['calls']) for k,x in r.gpu.items()}
 assert [totals[k] for k in ('requests','graphs','layers','prefill','decode','calls')]==[260,960,46080,15974400,187200,1271300]
 write('batch_execution_scope.csv',batches)
 save('dependency_validation.json',dict(status='PASS',totals=totals,trace_recheck='regression_results.json FINAL',GPU_calls=sum(shapes.values()),external_step_edges=60*15))
 save('task_conservation_report.json',dict(status='PASS',all_graphs=totals,executed_functional=stats,terminal_probe=False,native_weight_return_events_if_one_unchanged_stream_per_row=totals['GateUpDown']*294912,cost_only=True))
 save('message_conservation_report.json',dict(status='PASS',scope='six functional batches, serial ACK per fragment, bounded slots',paths=msg,delivered=sum(x['acks'] for x in stats),native=['native_att_messages.csv','native_exp_messages.csv']))
 save('system_deadlock_validation.json',dict(status='PASS',scope='tested finite runs, no general liveness proof',pending=0,completed=[x['batch'] for x in stats],bounded_by='depth 16 and single active fragment',retries=sum(x['retried'] for x in stats)))
 save('full_system_execution_validation.json',dict(status='PASS',scope='untimed real dispatch, 6 complete batches, no numerical outputs or physical timing claim',cases=stats,checks='inputs layers top8 hot cold scatter dependency outputs no_probe KV contexts UIDs omissions credits progress bounds aliases single_owner ACK release'.split(),real_data_numeric='NOT_VALIDATED',all_60_native='BLOCKED'))
if __name__=='__main__':run()
