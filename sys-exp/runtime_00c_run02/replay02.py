from common02 import *
from endpoint import Slot,pack,fmt
from system_runtime import Runtime
class Replay(Runtime):
 def submit_communication(self,path,st,sl,size,target):
  assert self.banks[st*1024+sl*16]['kind']==('ATT' if path in 'BC' else 'EXP')
  if path=='B':
   assert target not in self.receipts
   self.receipts.add(target)
   parts=[(8192,2048),(1024,32),(1024,32)] if self.step else [(size,32)]
  else:
   parts=[(size,dict(C=512,D=512,E=256)[path])]
   if path=='C':assert target in self.ready_att;self.ready_att.remove(target)
  assert sum(n for n,k in parts)==size and all(n%k==0 for n,k in parts)
  pieces=sum(n//k for n,k in parts)
  self.paths[path,'messages']+=1;self.paths[path,'fragments']+=pieces;self.paths[path,'payload']+=size
  self.stacks[st,path]+=size
  self.tally['messages']+=1;self.tally['acks']+=1
 def submit_memory_request(self,cid,node):
  self.receipts.remove(cid);super().submit_memory_request(cid,node)
 def submit_attention_task(self,cid):
  assert cid not in self.ready_att;super().submit_attention_task(cid);self.ready_att.add(cid)
 def submit_expert_task(self,node):
  assert self.routed and self.ready is None
  self.cold_started=True
  tok,slot,wt=self.check_group(node);e=node['expert'];l=node['layer']
  tag,p=self.w.resolve_expert_location(l,e)
  st,sl,g=[int(p[k+'_id']) for k in ['stack','slice','ecg']]
  assert tag=='cold' and p['ecg_uid']==node['ecg'] and node['stack']==st
  n=len(tok);base=int(self.off[self.base_idx+node['order']]-self.off[self.base_idx])
  assert n*4096<=self.limit['cold FP16 contiguous'] and (base+n)*8192<=self.limit['expert_result_FP32_envelope']
  q=Slot();got=[]
  def desc(i):
   t=int(tok[i]);u=t//(1 if self.step else self.L)
   return pack([i,self.bi,self.step,l,e,st,sl,g,u,t,int(slot[i]),4096*i,8192*(base+i),n,i,node['order']])
  d=desc(0)
  for i in range(n):
   assert q.request(d)
   if i+1<n:
    d=desc(i+1);assert not q.request(d);self.tally['retried']+=1
   # Every row executes the same verified credit transitions. No queue of data.
   r=q.row(lambda path,n:self.submit_communication(path,st,sl,n,i));q.history.clear()
   assert r[0]==i and r[12]==8192*(base+i) and r[9]==tok[i] and r[10]==slot[i]
   got.append(i)
  assert q.next==len(got)==n and q.live is None
  self.tally['cold']+=n;self.tally['peak']=1;self.tally['returned']+=n;self.cold.append(n);self.ready=e
def run():
 shutil.copyfile(A1/'gpu_latency_resolution_report.csv',Q/'gpu_latency_resolution_report.csv')
 r=Replay();stats=[];msg=[];kv=[];steps=[]
 assert r.cfg['queue']['reference']==1
 for prevrow in sorted(table('functional_batches'),key=lambda x:x['batch']):
  batch=prevrow['batch'];r.submit_workload(batch);r.bi=r.w.batches.index(batch);r.receipts=set();r.ready_att=set()
  for s in range(16):
   r.limit={x['tensor']:int(x['page_B']) for x in table('runtime_memory_lifetime') if x['case']==batch[:2]+('_Decode' if s else '_Prefill')}
   steps.append(r.step_graph(s));assert not r.receipts and not r.ready_att
  for cid in list(r.ctx.live):r.release_context(cid)
  z=r.ctx.report();B,L=r.B,r.L
  assert z['contexts']==48*B and z['appends']==z['GQA']==720*B and z['logical_KV_write_B']==B*(L+15)*48*2048
  kv.append(dict(batch=batch,**z))
  t={k:sum(x.get(k,0) for x in r.steps.values()) for k in 'layers nodes GPU hot cold scattered returned messages acks retried'.split()}
  assert all(t[k]==int(prevrow[k]) for k in t if k!='retried') and max(r.cold)==int(prevrow['max_group'])
  assert t['retried']==t['cold']-len(r.cold)
  for p in 'BCDE':
   size=r.paths[p,'payload'];pieces=r.paths[p,'fragments']
   assert size==dict(B=B*48*(L*2048+15*10240),C=B*48*15*16384,D=t['cold']*4096,E=t['cold']*8192)[p]
   assert size==sum(r.stacks[i,p] for i in range(6))
   msg.append(dict(batch=batch,path=p,messages=r.paths[p,'messages'],payload_B=size,fragments=pieces,consume_callbacks=pieces,header_B=pieces*32,padding_B=0,wire_B=size+pieces*32))
  stats.append(dict(batch=batch,**t,max_group=max(r.cold),max_credit=1,prefill_layers=48,decode_steps=15,missing_gpu_calls=sum(sum(x['unknown'].values()) for x in r.steps.values()),scope='UNTIMED_PROTOCOL_ONLY',physical='BLOCKED'))
  print(stats[-1],flush=True)
 write('functional_batches_v2.csv',stats);write('traffic_v2.csv',msg);save('functional_steps_v2.json',steps)
 save('kv_lifecycle_validation.json',dict(status='PASS',cases=kv))
 save('endpoint_resource_conservation.json',dict(scope='logical barriers, one fragment per handshake, implicit callback ACK; B/C use exact integer counts; no binding inferred from pending sets',messages=sum(x['messages'] for x in stats),acks=sum(x['acks'] for x in stats),fragments=sum(x['fragments'] for x in msg),credits_granted=sum(x['cold'] for x in stats),released=sum(x['returned'] for x in stats),outstanding=0,duplicate=0,kv=kv))
 save('functional_execution_validation_v2.json',dict(logical='PASS',physical='NO_GO',scope='six real batches with conditional E2 and symbolic A1-A3. No clock, no tensor arithmetic. Graph B/C barriers still require unproven cross-context retention.',batches=stats,nodes=sum(x['nodes'] for x in stats),rows=sum(x['scattered'] for x in stats),clock=None))
if __name__=='__main__':run()
