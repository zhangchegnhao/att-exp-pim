"""Untimed graph retirement consumes immutable Workload edges. Only Stacks.engine schedules timed events."""
from cutil import *
from workload_adapter import Workload,pa
from att_context_manager import Directory
from exp_task_admission import Credits
from gpu import key
from links import fragments
class Runtime:
 def __init__(self,native=None):
  self.native=native;self.w=Workload(FINAL,SRCGPU);self.cfg=conf('assumptions.yaml')
  self.gpu={key(x):x for x in rows(Q/'gpu_latency_resolution_report.csv')}
  self.banks=jf('stack_resource_registry')['banks'];self.pending=None
 def advance_global_time(self,t):
  if self.native is None:raise ValueError('symbolic only')
  self.native.advance_global_time(t)
 def submit_workload(self,batch,layer=None):
  if getattr(self,'ctx',None) and self.ctx.live:raise ValueError('live workload')
  self.batch=batch;self.layer=layer;self.req=list(self.w.iter_prefill_requests(batch));self.ctx=Directory(batch,self.req)
  self.B,self.L=self.w.schema['protocol']['cases'][batch[:2]]
  self.steps={};self.paths=Counter();self.stacks=Counter();self.ledger=[];self.cold=[];self.steps_done=0
  self.tokens={(x['request_id'],int(x['step'])):x for x in self.w.tokens if x['batch_id']==batch}
  self.previous=None;self.steps_native=False
 def validate_dependencies(self,g):return self.w.validate_task_dependencies(g)
 def poll_completion(self):
  item=self.pending;self.pending=None;return item
 def release_context(self,cid,last=15):self.ctx.release(cid,last)
 def submit_gpu_operator(self,node):
  x=self.gpu[node['shape']];op=node['op']
  if x['unit_ns']:self.times[x['status']]+=float(x['unit_ns'])
  else:self.terms[x['parameter']]+=1
  self.tally['GPU']+=1;self.shapes[node['shape']]+=1
  if op=='Router':self.routed=True
  if op=='HotExpert':
   assert self.routed and not self.cold_started
   self.scatter(node);self.tally['hot']+=node['rows']
  if op=='WeightedCombine':
   assert self.routed and self.join.all() and self.join.size==node['slots'] and self.ready is None
   self.tally['combine']+=1
 def scatter(self,node):
  token,slot,wt=self.check_group(node)
  self.join[token,slot]=True
  self.tally['scattered']+=len(token)
 def check_group(self,node):
  i=self.base_idx+node['order'];s=slice(self.off[i],self.off[i+1])
  assert self.e[i]==node['expert'] and self.ll[i]==node['layer'] and self.ss[i]==self.step and self.ord[i]==node['order']
  tok=self.tok[s];slot=self.slot[s];weights=self.wt[s]
  assert len(tok)==node['rows'] and not self.join[tok,slot].any()
  return tok,slot,weights
 def submit_memory_request(self,cid,node):
  self.ctx.select(cid,self.step,node['positions'],node['layer'])
  if not self.step:self.ctx.finish(cid,False)
  else:self.ctx.save_append(cid)
 def submit_attention_task(self,cid):
  self.ctx.restore_for_compute(cid)
  assert self.ctx.live[cid]==(self.L+self.step,self.step,'visible') and self.step
  self.ctx.finish(cid,True)
  self.tally['attention']+=1
 def submit_communication(self,path,st,sl,size,target):
  # Strict graph barrier, one in-flight fragment, no clock. UID = graph op / target / offset.
  bank=self.banks[st*1024+sl*16]
  assert bank['kind']==('ATT' if path in 'BC' else 'EXP')
  pieces=0;done=0
  for off,n in fragments(size,self.cfg['wire']['endpoint_B']):
   assert not self.slot_busy and done==off
   self.slot_busy=(self.current,target,off)
   pieces+=1;done+=n
   self.slot_busy=None
  assert done==size and size%32==0
  self.paths[path,'messages']+=1;self.paths[path,'fragments']+=pieces;self.paths[path,'payload']+=done
  self.stacks[st,path]+=size
  self.tally['messages']+=1;self.tally['acks']+=1
 def submit_expert_task(self,node):
  assert self.routed and self.ready is None
  self.cold_started=True
  tok,slot,weights=self.check_group(node)
  tag,p=self.w.resolve_expert_location(node['layer'],node['expert'])
  st=int(p['stack_id']);sl=int(p['slice_id'])
  assert tag=='cold' and p['ecg_uid']==node['ecg'] and node['stack']==st
  n=len(tok);returned=np.zeros(n,bool);depth=self.cfg['queue']['reference']
  def message(i,path):
   ident=(p['ecg_uid'],self.req[int(tok[i])//(1 if self.step else self.L)]['request_id'],int(tok[i]),int(slot[i]),path)
   self.submit_communication(path,st,sl,4096 if path=='D' else 8192,ident)
  def recv(i):
   assert not returned[i];message(i,'E');returned[i]=True
  q=Credits(n,depth).execute(iter,lambda i:message(i,'D'),recv)
  assert returned.all() and q.tail==n
  self.tally['retried']+=q.stalls;self.tally['peak']=max(self.tally['peak'],q.peak)
  self.tally['cold']+=n;self.tally['returned']+=q.tail;self.cold.append(n)
  self.ready=node['expert']
 def load_phase(self,step):
  name=self.batch+('_DECODE' if step else '_PREFILL')+'.parquet'
  def tab(tag):return pa.Table.from_batches(self.w.reader.stream(SRCGPU/('evaluation_'+tag+'_trace.parquet')/name)).combine_chunks()
  a=tab('decode' if step else 'prefill');d=tab('dispatch')
  def flat(t,k):return t[k].chunk(0).values.to_numpy(zero_copy_only=False)
  self.off=d['original_token_indices'].chunk(0).offsets.to_numpy()
  self.e,self.ll,self.ss,self.ord=[d[k].chunk(0).to_numpy() for k in ['expert_id','layer_id','decode_step','dispatch_order']]
  self.tok,self.slot,self.wt=[flat(d,k) for k in ['original_token_indices','topk_slot','router_weights']]
  assert np.array_equal(self.tok,flat(d,'scatter_indices'))
  nn=self.B*(1 if step else self.L);idx=(self.tok*8+self.slot).reshape(-1,nn*8)
  assert np.all(np.sort(idx)==np.arange(nn*8)) and len(idx)==(720 if step else 48)
  assert np.array_equal(flat(d,'request_index'),self.tok//(nn//self.B))
  for k,ref in [('selected_expert_ids',np.repeat(self.e,np.diff(self.off))),('router_weights',self.wt)]:
   v=np.take_along_axis(flat(a,k).reshape(idx.shape),idx,axis=1).ravel()
   assert np.array_equal(v.view('u4') if k=='router_weights' else v,ref.view('u4') if k=='router_weights' else ref)
  assert not (self.wt.view('u4')&65535).any() and np.isfinite(self.wt).all() and self.wt.min()>=0
  assert np.max(np.abs(flat(a,'router_weights').reshape(-1,8).sum(1,dtype=float)-1))<=.006
  self.starts=np.flatnonzero(self.ord==0)
 def step_graph(self,s):
  if s!=self.steps_done or s>15:raise ValueError('generation order')
  if s<2:self.load_phase(s)
  g=self.w.build_layer_task_graph(self.batch,s,self.layer);self.validate_dependencies(g);self.step=s
  for req in self.req:
   t=self.tokens[req['request_id'],s];gen=json.loads(req['generated'])
   assert int(t['context'])==self.L+s and int(t['generated'])==gen[s] and int(t['input_count'])==(1 if s else self.L)
   if s:assert int(t['consumed'])==gen[s-1]
  self.tally=Counter();self.shapes=Counter();self.terms=Counter();self.times=Counter();self.slot_busy=None;self.ready=None
  done=set();self.routed=False;self.cold_started=False
  for i,node in enumerate(g['nodes']):
   l=node['layer'];op=node['op'];self.current=(self.batch,s,i)
   assert self.current not in done and (i==0 or self.previous==(self.batch,s,i-1)) and self.pending is None
   if op=='Q':
    self.routed=self.cold_started=False;self.join=np.zeros((self.B*(1 if s else self.L),8),bool)
    self.base_idx=self.starts[(max(0,s-1))*48+l]
   if node['type']=='GPUOperatorTask':self.submit_gpu_operator(node)
   elif op in ['GPU_to_ATT','ATT_to_GPU']:
    for u in range(self.B):
     cid=self.w.kv[self.batch[:2],l,u];st,sl,*_=self.ctx.maps[cid]
     if op=='GPU_to_ATT':self.submit_communication('B',st,sl,10240 if s else self.L*2048,cid)
     else:self.submit_communication('C',st,sl,16384,cid)
   elif op in ['KVWrite','KVAppend']:
    for cid in node['contexts']:self.submit_memory_request(cid,node)
   elif op=='GQA':
    for cid in node['contexts']:self.submit_attention_task(cid)
   elif op=='GPU_to_EXP':
    assert self.ready is None and g['nodes'][i+1]['expert']==node['expert']
    self.send=node['expert']
   elif op=='GateUpDown':
    assert self.send==node['expert'];self.submit_expert_task(node);self.send=None
   elif op=='EXP_to_GPU':
    assert self.ready==node['expert'];self.scatter(node);self.ready=None
   else:raise ValueError(op)
   self.pending=self.current;self.previous=self.poll_completion()
   assert self.previous==self.current and self.poll_completion() is None
   done.add(self.current)
   if self.layer is not None:self.ledger.append(dict(step=s,uid=i,op=op,layer=l,parent=i-1 if i else 'prior barrier',rows=node.get('rows'),expert=node.get('expert')))
  r=self.tally;layers=48 if self.layer is None else 1
  assert r['hot']+r['cold']==r['scattered']==layers*8*self.B*(1 if s else self.L) and r['cold']==r['returned']
  assert r['messages']==r['acks'] and not self.slot_busy and len(done)==len(g['nodes']) and r['combine']==layers
  assert r['attention']==(layers*self.B if s else 0)
  self.steps[s]=dict(batch=self.batch,step=s,nodes=len(done),layers=layers,**r,known=dict(self.times),unknown=dict(self.terms))
  self.steps_done+=1
  return self.steps[s]
