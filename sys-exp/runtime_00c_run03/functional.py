from endpoint3 import *
from system_runtime import Runtime
from gpu import key
class Candidate(Runtime):
 def __init__(self):
  super().__init__();self.index={k:i for i,k in enumerate(self.gpu)}
  self.ep={(v['stack_id'],v['slice_id']):Endpoint(v['kind'],v['stack_id'],v['slice_id']) for v in j('pim_endpoint_resource_manifest')['endpoints']}
  self.uid=0;self.hwm=defaultdict(Counter);self.switch=[];self.planned={};self.receipts=set()
 def event(self,*args):
  self.trace.append((self.step,self.current[-1],self.l,*args))
 def submit_gpu_operator(self,node):
  self.l=node['layer'];op=node['op']
  if op in ('O','Router'):assert not self.planned and not self.receipts and not self.ctx.busy
  super().submit_gpu_operator(node)
  if op=='Scatter':
   assert self.join.all() and self.join.size*8192<=self.limit['scatter_FP32']
  self.event('GPU',self.index[node['shape']],op)
 def submit_communication(self,path,st,sl,size,target):
  # Original nodes are outer barriers, transfer data lazily per context.
  if path=='B':
   assert target not in self.planned
   offset=len(self.planned)*size
   assert offset+size<=self.limit['FP16 KV or QKV packet source']
   self.planned[target]=(offset,size)
  else:
   assert path=='C' and target in self.receipts;self.receipts.remove(target)
 def one(self,ep,d,n,dst):
  self.uid+=1;assert self.uid==d[0]
  ep.compact(DESC.pack(*d),n,dst)
  assert ep.state=='FREE' and ep.released==ep.issued
  hw=self.hwm[self.batch,ep.kind,ep.st,ep.sl]
  hw['rx_B']=max(hw['rx_B'],n);hw['transactions']+=1
  hw['control_reserved_B']=CTRL;hw['credit_peak']=1
  hw['tx_B']=max(hw['tx_B'],0 if n==16384 else len(ep.tx))
  self.paths['D' if ep.kind=='EXP' else 'B']+=n
  if n!=16384:self.paths['E' if ep.kind=='EXP' else 'C']+=len(ep.tx)
 def submit_memory_request(self,cid,node):
  off,size=self.planned.pop(cid);st,sl,cap,last,req,l=self.ctx.maps[cid]
  assert l==self.l
  u=int(cid.split('.')[1][1:]);ep=self.ep[st,sl];assert ep.kind=='ATT' and off==u*size
  s=self.step;L=self.L+s
  assert self.ctx.live.get(cid)==((L-1,s-1,'saved') if s else None)
  pages=[]
  for k in ([(L-1)//32] if s else range(L//32)):
   for h in range(4):
    lo,hi=self.ctx.pages[cid][h,k%2];addr=lo+k//2*16384
    assert addr+16384<=hi and addr>>28==64*st+sl
    pages.append(addr)
    if not s:
     base=off+(k*4+h)*16384;assert base+16384<=off+size
     self.one(ep,[self.uid+1,self.bi,0,l,0,st,sl,h,u,k,0,base,addr&0xffffffff,addr>>32,0,0],16384,addr&0xffffffff)
  if s:
   assert size==10240 and (u+1)*16384<=self.limit['FP32 ATT return']
   self.one(ep,[self.uid+1,self.bi,s,l,0,st,sl,0,u,L-1,0,off,u*16384,1,0,0],10240,u*16384)
   self.receipts.add(cid)
  # select publishes only once the entire local write/drain is visible
  self.ctx.select(cid,s,node['positions'],l);self.ctx.finish(cid,bool(s))
  self.tally['messages']+=1+bool(s);self.tally['acks']+=1+bool(s)
  self.event('ATT' if s else 'PAGE',st,sl,u,L,cid)
  if s==1 and l==0:self.switch.append(dict(batch=self.batch,cid=cid,st=st,sl=sl,source=off,return_offset=u*16384,history=L,credit_end=0))
 def submit_attention_task(self,cid):
  assert cid in self.receipts and self.ctx.live[cid]==(self.L+self.step,self.step,'saved')
  self.tally['attention']+=1
 def submit_expert_task(self,node):
  assert self.routed and self.ready is None and not self.planned and not self.receipts;self.cold_started=True
  tok,slot,wt=self.check_group(node);e=node['expert'];l=node['layer']
  tag,p=self.w.resolve_expert_location(l,e)
  st,sl,g,z=[int(p[k]) for k in ('stack_id','slice_id','ecg_id','slot')]
  assert tag=='cold' and p['ecg_uid']==node['ecg'] and node['stack']==st and z<6
  n=len(tok);base=int(self.off[self.base_idx+node['order']]-self.off[self.base_idx]);ep=self.ep[st,sl]
  assert ep.kind=='EXP' and n*4096<=self.limit['cold FP16 contiguous'] and (base+n)*8192<=self.limit['expert_result_FP32_envelope']
  assert (base+n)*16<=self.limit['permutation_pair'] and self.limit['GPU credit descriptors']>=64
  for i in range(n):
   t=int(tok[i]);k=int(slot[i]);u=t//(1 if self.step else self.L)
   assert 0<=u<self.B and 0<=k<8
   self.one(ep,[self.uid+1,self.bi,self.step,l,e,st,sl,g,u,t,k,i*4096,8192*(base+i),n,i,node['order']],4096,8192*(base+i))
  self.event('EXP',st,sl,g,z,n,e)
  self.tally['messages']+=2*n;self.tally['acks']+=2*n
  self.tally['cold']+=n;self.tally['returned']+=n;self.cold.append(n);self.ready=e
def run():
 for name in ('runtime_capacity_validation_v3','updated_physical_mapping_validation','exp_tagged_protocol','att_tagged_protocol','synthetic_gqa','exp_endpoint_backpressure_tests','att_endpoint_backpressure_tests','exp_endpoint_timing_tests','att_endpoint_timing_tests'):assert j(name)['status']=='PASS'
 r=Candidate();stats=[];steps=[];kv=[];t0=time.perf_counter()
 for old in rows(A2/'functional_batches_v2.csv'):
  batch=old['batch'];r.submit_workload(batch);r.bi=r.w.batches.index(batch);r.trace=[]
  for s in range(16):
   r.limit={x['tensor']:int(x['page_B']) for x in table('runtime_memory_lifetime') if x['case']==batch[:2]+('_Decode' if s else '_Prefill')}
   assert min(r.limit[k] for k in ('send_staging','receive_staging'))>=544
   steps.append(r.step_graph(s));assert not r.planned and not r.receipts
  for cid in list(r.ctx.live):r.release_context(cid)
  z=r.ctx.report();B,L=r.B,r.L
  assert z['contexts']==48*B and z['appends']==z['GQA']==720*B and z['logical_KV_write_B']==B*(L+15)*48*2048
  kv.append(dict(batch=batch,**z))
  t={k:sum(x.get(k,0) for x in r.steps.values()) for k in 'layers nodes GPU hot cold scattered returned messages acks'.split()}
  assert all(t[k]==int(old[k]) for k in t) and max(r.cold)==int(old['max_group'])
  assert r.paths==dict(B=B*48*(L*2048+15*10240),C=B*48*15*16384,D=t['cold']*4096,E=t['cold']*8192)
  assert all(q.state=='FREE' and q.issued==q.released for q in r.ep.values())
  path=Q/(batch+'_ordered.csv')
  with path.open('w',newline='') as fp:csv.writer(fp).writerows(r.trace)
  stats.append(dict(batch=batch,**t,trace_sha256=sha(path),max_group=max(r.cold),fragments=sum(r.paths.values())//512,wire_B=sum(r.paths.values())*17//16,**r.paths))
  print(stats[-1],flush=True)
 for kind in SIZE:
  marks=[dict(batch=b,st=st,sl=sl,**v,capacity_B=sum(SIZE[k])+4096) for (b,k,st,sl),v in r.hwm.items() if k==kind]
  assert all(v['rx_B']+v['tx_B']+v['control_reserved_B']<=v['capacity_B'] for v in marks)
  write(kind.lower()+'_endpoint_high_watermark_v3.csv',marks)
  save(kind.lower()+'_endpoint_capacity_validation_v3.json',dict(status='PASS',reserved_per_slice_B=sum(SIZE[kind])+4096,control_used_B=CTRL,peak_rx_B=max(v['rx_B'] for v in marks),peak_tx_B=max(v['tx_B'] for v in marks),max_credit=1,outstanding=0,transactions=sum(v['transactions'] for v in marks)))
 save('att_context_on_demand_tests.json',dict(status='PASS',cases=r.switch,kv=kv,worker_query_peak_B=2048,rf_limit_B=4096,VTB='drained per context'))
 write('functional_batches_v3.csv',stats);save('functional_steps_v3.json',steps)
 assert sum(x.fragments for x in r.ep.values())==sum(x['fragments'] for x in stats)
 save('functional_execution_validation_v3.json',dict(status='PASS',scope='untimed per-fragment generated byte tags with bounded C++ SRAM and macro retirement, real route and dispatch bits, CPU tagged fixtures separately',batches=stats,**{k:sum(x[k] for x in stats) for k in ('nodes','cold','scattered','messages','acks','fragments')},grants=r.uid,returned=sum(x.released for x in r.ep.values()),live=0))
 print('elapsed',time.perf_counter()-t0)
if __name__=='__main__':run()
