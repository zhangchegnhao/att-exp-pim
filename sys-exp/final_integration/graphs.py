from util_final import *
from workload_adapter import Workload
w=Workload(R,D)
assert len(list(w.iter_prefill_requests()))==260 and len(list(w.iter_decode_steps()))==3900
for x in read(R/'local_examples.json'):
 b,s,l=x['batch_id'],x['decode_step'],x['layer_id'];d=w.get_expert_dispatch(b,s,l);a=w.get_router_selection(b,s,l)
 assert d.slice(x['dispatch_order'],1).to_pylist()==[x]
 for y in w.reader.expand(x):
  r=a.slice(y['token_index'],1).to_pylist()[0]
  assert r['request_id']==y['request_id'] and r['selected_expert_ids'][y['slot']]==y['expert_id'] and r['router_weights'][y['slot']]==y['weight']
hist=Counter();summ=[];prev=[]
for batch in w.batches:
 for step in range(16):
  g=w.build_layer_task_graph(batch,step)
  assert w.validate_task_dependencies(g)
  a=g['nodes'];assert [x['layer'] for x in a if x['op']=='WeightedCombine']==list(range(48))
  if step:prev.append(dict(batch=batch,source_step=step-1,target_step=step,producer='Sampling',consumer='Embedding'))
  if batch=='K1-00' and step<2:
   sample=w.build_layer_task_graph(batch,step,0);assert w.validate_task_dependencies(sample)
   save(g['phase'].lower()+'_task_graph_sample.json',sample)
  for x in a:
   if 'shape' in x:hist[(batch[:2],)+x['shape']]+=1
  summ.append(dict(batch=batch,step=step,nodes=len(a),edges=len(g['DependencyEdge']),experts=sum(x['op'] in ('HotExpert','GateUpDown') for x in a)))
assert sum(r['experts'] for r in summ)==len(w.calls)
write('graph_shape_counts.csv',[dict(case=c,phase=p,op=op,b=b,length=l,m=m,calls=n) for (c,p,op,b,l,m),n in sorted(hist.items())])
write('step_dependencies.csv',prev);write('graph_checks.csv',summ)
save('full_model_dependency_validation.json',dict(status='PASS',graphs=len(summ),step_edges=len(prev),layers=len(summ)*48,nodes=sum(x['nodes'] for x in summ),expert_calls=len(w.calls),mode='strict blocking per batch, no timeline'))
bad=[]
for change in ('cycle','missing','identity','count'):
 g=w.build_layer_task_graph('K1-00',0,0);job=next(r for r in g['nodes'] if r['op']=='HotExpert')
 if change=='cycle':g['DependencyEdge'][-1]=(1,0)
 elif change=='missing':g['nodes'].pop()
 elif change=='identity':job['expert']+=1
 else:job['rows']+=1
 try:w.validate_task_dependencies(g)
 except ValueError:bad.append(change)
assert len(bad)==4
save('workload_adapter_tests.json',dict(status='PASS',tests=['partition selection','original expansion','scatter and weight join','single layer','full graphs','all 60 batch timelines as dependencies only'],rejected=bad))
shutil.copyfile(F/'workload_adapter.py',R/'workload_adapter.py')
