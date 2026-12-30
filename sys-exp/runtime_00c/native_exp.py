from cutil import *
from exp_task_admission import Credits
from multi_stack_runtime import Stacks
from links import Link
from core import fixture,PARAM
from experiments.run_phase_b import simulate,tasks
from expert_die_sim.placement import Residency,topology
from workload_adapter import Workload
cold=csvf('cold_expert_placement')
def group(m,link,w,x):
 layer=x['layer_id'];e=x['expert_id'];n=x['expert_token_count'];tag,p=w.loc[layer,e]
 assert tag=='cold' and x['original_token_indices']==x['scatter_indices']
 st=int(p['stack_id']);sl=int(p['slice_id']);base=sl<<28;addr=(st<<34)+base
 members=[r for r in cold if int(r['stack_id'])==st and int(r['slice_id'])==sl]
 name=f"{x['batch_id']}/{x['decode_step']}/{layer}/{e}";results=[];returned=[]
 def msg(i,path):
  tok=x['original_token_indices'][i];rid=x['request_id'][x['request_index'][i]]
  link.transfer(f'{name}/{i}/{path}',path,addr,4096 if path=='D' else 8192,rid,layer,tok,p['ecg_uid'])
 def work(ids):
  params,_=fixture(len(ids));placement=Residency(params,topology(16,4),[((int(r['layer_id']),int(r['expert_id'])),int(r['ecg_id'])) for r in members])
  for r in members:
   for k in ['gate_weight_addresses','up_weight_addresses','down_weight_addresses']:
    assert [addr+a for a in placement.rows[int(r['layer_id']),int(r['expert_id'])][k]]==json.loads(r[k])
  jobs=tasks([[e]]*len(ids),[0]*len(ids),layer)
  for job,i in zip(jobs,ids,strict=True):job.update(token_id=x['original_token_indices'][i],input_id=f'{name}/{i}')
  d=m.select(st);start=align(m.now,1000);d.advance(start);before=d.drain();m.libs[st].exp_attach(base,start)
  world,k=simulate(params,placement,jobs)
  end=start+max(r['end'] for r in world.records)*PARAM['pu_ps'];d.advance(end);a=d.drain()
  assert a['completed']-before['completed']==k['returned']==world.expected==294912*len(ids)
  assert a['internal_B']-before['internal_B']==k['physical_weight_payload_bytes'] and not a['external_B']
  assert k['allocated_peak_bytes']<=params['fifo']==256 and k['macs']==4718592*len(ids) and not any(world.waiting)
  assert all(r['output_bytes']==8192 and r['ecg_id']==int(p['ecg_id']) for r in world.records)
  m.complete(name+'/'+str(ids.start),st,'EXP_EXEC',end,'GateUpDown')
  results.append(dict(uid=name,stack=st,slice=sl,ecg=int(p['ecg_id']),rows=len(ids),offset=ids.start,start_ps=start,finish_ps=end,weight_B=k['physical_weight_payload_bytes'],MACs=k['macs'],fifo_peak_B=k['allocated_peak_bytes'],returns=k['returned'],busy_cycles=k['mac_busy_cycles'],tokens=[r['token_id'] for r in world.records]))
  print(name,len(ids),end,flush=True)
  for r in world.records:
   returned.append(r['token_id']);yield ids[r['task']]
 q=Credits(n,conf('assumptions.yaml')['queue']['reference']).execute(work,lambda i:msg(i,'D'),lambda i:msg(i,'E'))
 assert returned==x['scatter_indices'] and sum(r['rows'] for r in results)==q.tail==n
 return dict(uid=name,dispatched=n,executed=len(returned),returned=q.tail,peak=q.peak,retries=q.stalls,slots=x['topk_slot'],records=results)
def run():
 w=Workload(FINAL,SRCGPU);m=Stacks();link=Link(m);gs=[]
 for step,l,es in [(1,6,None),(0,0,[35]),(0,6,None)]:
  for x in w.get_expert_dispatch('K1-00',step,l).to_pylist():
   if x['cold'] and (es is None or x['expert_id'] in es):gs.append(group(m,link,w,x))
 m.engine.validate(len(m.uids),serial=True)
 assert max(x['retries'] for x in gs)>=2
 save('exp_prefill_execution_tests.json',dict(status='PASS',groups=gs,scope='independent K1 local diagnostics, no GPU time or real tensors',timeline=m.timeline(),domains=m.results()))
 write('exp_large_dispatch_results.csv',[r for g in gs for r in g['records']])
 write('native_exp_messages.csv',link.records)
 save('exp_completion_conservation.json',dict(status='PASS',**{k:sum(r[k] for r in gs) for k in ['dispatched','executed','returned']},messages=len(link.records),per_row_MACs=4718592))
if __name__=='__main__':run()
