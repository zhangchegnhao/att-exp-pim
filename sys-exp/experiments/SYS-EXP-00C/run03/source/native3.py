"""Independent candidate boundary hooks. No edits to imported kernels."""
from contract import *
import native_exp as e, native_att as a, att_port, core
import expert_die_sim.task_manager as tm
from fast_mode_backend.adapter import activate
from att_dram.reduction.network import Bus
from communication_adapter import CommunicationAdapter
shared=None
class Capture:
 def __init__(self,kind,mode):
  self.kind=kind;self.mode=mode;self.free=self.wait=self.peak=0;self.pending={};self.events=[];self.seen=set()
 def accept(self,t,idx,n):
  assert idx not in self.seen and 0<=idx<32 and n==(256 if self.kind=='EXP' else 512)
  self.seen.add(idx)
  slot=next(x for x in range(2) if x not in self.pending.values());self.pending[idx]=slot
  self.peak=max(self.peak,len(self.pending))
  ready=t+(256 if self.mode=='slow' else 0)
  start=max(self.free,ready)
  end=start+(0 if self.mode=='bypass' else 2*n//32)
  self.wait+=start-t;self.free=end
  self.events.append(dict(index=idx,slot=slot,arrival=t,start=start,ack=end))
  return end
 def release(self,t,i):
  assert next(r['ack'] for r in self.events if r['index']==i)==t
  del self.pending[i]
 def check(self):
  assert not self.pending and self.seen==set(range(32))
  assert all(x['ack']<=y['start'] for x,y in zip(self.events,self.events[1:]))
  return dict(tx_wait_cycles=self.wait,latch_peak=self.peak,tx_first=self.events[0]['arrival'],tx_last=self.free,tx_busy_cycles=sum(x['ack']-x['start'] for x in self.events))
class Sink(tm.Fabric):
 def send(self,s,op,t,src,dst,size,fanout,finish,ready):
  def recv():
   s.busy=True
   end=cap.accept(s.now,t,size)
   def ack():
    cap.release(s.now,t);s.busy=False;finish()
   if end==s.now:ack()
   else:s.queue.push(end,ack,'endpoint ACK')
  return super().send(s,op,t,src,dst,size,fanout,recv if op=='output_collection' else finish,ready)
offer0=Bus.offer
def offer(bus,t,k,n,src,dst,x,cb,header=0):
 def recv(t):
  i=x.desc.head;end=cap.accept(t,i,n)
  def ack(t):
   cap.release(t,i);cb(t)
  if end==t:ack(t)
  else:bus.s.at(end,ack)
 return offer0(bus,t,k,n,src,dst,x,recv if bus.name=='output.0' else cb,header)
class Probe:
 def __init__(self,name,link,mode):
  self.m=m=shared if shared is not None else e.Stacks();self.name=name;self.count=len(m.uids);self.link=link;self.mode=mode
  self.api=CommunicationAdapter(reg,LINK[link])
  assert m.d[0].times['nREFI']*769==REF
  print(name,m.d[0].times,flush=True)
 def move(self,path,n):
  # Compare one primitive against B3 for each transfer. Repeated
  # independent reservations compose exactly under the strict barrier.
  m=self.m;kind='EXP' if path in 'DE' else 'ATT';api=self.api
  api.advance_system_time(m.now);end=api.submit_transfer(self.count,path,(self.st<<34)+(self.sl<<28),512,32)
  net,port=fees(kind,n,self.link)
  assert (end-m.now)*(n//512)==net
  api.advance_system_time(end);rec,=api.poll_completed_transfers();assert not rec['queue_ps']
  self.done('link','DATA_TRANSFER',m.now+net+port,path)
 def done(self,st,op,end,key):
  self.count+=1;self.m.complete(str(self.count),st,op,int(end),key)
 def begin(self,st,sl,kind,n):
  global cap
  self.st=st;self.sl=sl;self.kind=kind;m=self.m
  self.t=m.now;self.move('D' if kind=='EXP' else 'B',n)
  ck=CLK[kind];self.inB=n
  t=align(m.now+local(kind,n),ck)
  self.done(st,'WAIT',t,'RX service and alignment')
  cap=Capture(kind,self.mode)
  self.d=d=m.select(st);self.before=d.drain();self.start=m.now
  self.initial=[m.libs[st].state(sl*16+i) for i in range(16)]
  return d
 def finish(self,op,end,**data):
  m=self.m;d=self.d;self.done(self.st,dict(EXP='EXP_EXEC',ATT='ATT_EXEC',PAGE='MEM_WRITE')[op],end,op)
  stats=d.drain();assert stats['pending']==0
  final=[m.libs[self.st].state(self.sl*16+i) for i in range(16)]
  if op!='PAGE':
   data.update(cap.check());self.move('E' if op=='EXP' else 'C',SIZE[self.kind][1])
   for event in cap.events:hand.append(dict(seq=self.name,index_in_sequence=len(out),**event))
  out.append(dict(seq=self.name,op=op,mode=self.mode,link=self.link,stack=self.st,sl=self.sl,t=self.t,start=self.start,end=end,finish=m.now,rx=self.inB,phase=self.start%REF,initial=','.join(map(str,self.initial)),final=','.join(map(str,final)),**data,**{k:stats[k]-self.before[k] for k in ('ACT','PRE','refresh','command_busy_ps','local_busy_ps','internal_B','completed','queue_to_issue_ps')}))
  assert self.m.now>self.start
 def check(self):
  self.m.engine.validate(len(self.m.uids),serial=True)
  assert all(not z['pending'] for z in self.m.results())
def expert(batch,scenario,mode,count,layer=0):
 probe=Probe(batch+'-exp-'+mode,scenario,mode);m=probe.m
 groups=[r for r in w.get_expert_dispatch(batch,0,layer).to_pylist() if r['cold']]
 chosen={}
 for x in groups:chosen.setdefault(int(w.loc[layer,x['expert_id']][1]['ecg_id']),x)
 sel=list(chosen.values());x=max(groups,key=lambda x:x['expert_token_count'])
 for i in range(count):
  item=x if i<3 else sel[(i-3)%len(sel)]
  ex=item['expert_id'];p=w.loc[layer,ex][1];st,sl,g,slot=[int(p[k]) for k in ('stack_id','slice_id','ecg_id','slot')];base=sl<<28
  params,_=e.fixture(1);members=[r for r in e.cold if int(r['stack_id'])==st and int(r['slice_id'])==sl]
  pl=e.Residency(params,e.topology(16,4),[((int(r['layer_id']),int(r['expert_id'])),int(r['ecg_id'])) for r in members])
  addr=pl.rows[layer,ex]['gate_weight_addresses']
  assert [q+(st<<34)+base for q in addr]==json.loads(p['gate_weight_addresses'])
  jobs=e.tasks([[ex]],[0],layer);jobs[0].update(token_id=item['original_token_indices'][i%item['expert_token_count']])
  d=probe.begin(st,sl,'EXP',4096)
  if i in [1,2]:
   # Independent setup stimulus outside measured transaction
   m.probe(st,'seed'+str(i),[(2,base+q+1024*(i-1),False,32) for q in addr])
   probe.done(st,'WAIT',align(m.now+1,1000),'alignment')
   probe.start=m.now;probe.before=d.drain();probe.initial=[m.libs[st].state(sl*16+j) for j in range(16)]
  m.libs[st].exp_attach(base,m.now)
  world,k=e.simulate(params,pl,jobs);rec,=world.records
  assert k['returned']==294912 and k['macs']==4718592 and k['allocated_peak_bytes']<=256
  end=m.now+rec['end']*1000;d.advance(end)
  probe.finish('EXP',end,e=ex,g=g,slot=slot,token=jobs[0]['token_id'],seed=i if i in (1,2) else 0,mac_cycles=k['mac_busy_cycles'],supply_cycles=k['weight_supply_stall_cycles'])
  assert out[-1]['internal_B']==9437184
 probe.check()
def attention(batch,scenario,mode,ids,steps):
 probe=Probe(batch+'-att-'+mode,scenario,mode);m=probe.m;req=list(w.iter_prefill_requests(batch));length=int(req[0]['length']);state={}
 for rid in ids:
  key=f'{batch[:2]}.R{rid}.L0';rr=[x for x in kv if x['kv_context_id']==key]
  st,sl=[int(rr[0][k+'_id']) for k in ['stack','slice']];base=sl<<28
  spans={int(r['start'])>>24&15:(int(r['start'])%(1<<34),int(r['stop'])%(1<<34)) for r in rr}
  if not state:
   d=m.select(st);proxy=a.Mapped(d);ctx=a.Context.__new__(a.Context);ctx.domain=proxy
   dev=ctx.dev=a.InitializeAttDRAM(a.AttDRAMWorkload(32,4,length),a.A,{'capacity':d.bounds[1]},fast=False)
   dev.AllocateKVCache();assert dev.strategy=='Extended-M6'
   mem=ctx.mem=dev.d=dev.buf.d=a.Local(proxy,dev.h,base)
  assert d is m.select(st) and base==mem.base and not dev.buf.active and len(spans)==8
  proxy.spans=spans;state[rid]=(dev.w,dev.plan,spans)
  for ext in dev.plan.extents:
   page=a.Page(dev.w,*ext);k=ext[2]
   probe.begin(st,sl,'ATT',16384);dev.buf.now=d.now//mem.pu;mem.origin=d.now;mem.step=0
   for v in [False,True]:dev.buf.command(a.writes(page,v,range(k*32,(k+1)*32)),'prompt')
   assert len(mem.history)==512 and len(set(r['physical'] for r in mem.history))==512
   lo=min(r['physical'] for r in mem.history);assert max(r['physical'] for r in mem.history)==lo+16384-32
   probe.finish('PAGE',dev.buf.now*mem.pu,rid=rid,k=k,addr=lo,L=length)
   mem.history.clear()
  print('prompt',rid,length,flush=True)
 for step in range(1,steps+1):
  for rid in ids:
   dev.w,dev.plan,proxy.spans=state[rid]
   assert not dev.buf.active and dev.w.length==length+step-1
   probe.begin(st,sl,'ATT',10240)
   z,rr=ctx.task(append=True)
   written={r['physical']:r for r in rr if r['wr']}
   seen={r['physical'] for r in rr if not r['wr'] and r['physical'] in written and r['issue_ps']>=written[r['physical']]['visible_ps']}
   assert len(written)==len(seen)==32 and z['vtb_bypass']>0 and not z['pending']
   dev.buf.now=dev.now;dev.buf.drain();dev.now=dev.buf.now;d.advance(dev.now*mem.pu);dev.ReleaseContext(False)
   assert not dev.buf.active and not any(dev.buf.pages.values()) and not dev.buf.spilled
   dev.descriptors=a.meta(dev.w,dev.plan,dev.h);state[rid]=(dev.w,dev.plan,proxy.spans)
   probe.finish('ATT',d.now,rid=rid,step=step,L=dev.w.length,raw=len(seen),bypass=z['vtb_bypass'],drain=d.now-z['finish_ps'],macs=z['macs'],issue=z['issue_cycles'])
   mem.history.clear();print(rid,step,out[-1]['internal_B'],flush=True)
 probe.check()
if __name__=='__main__':
 kind,level,part=sys.argv[1:];prefix=f'{kind}_{level}_{part}'
 if level=='fast':activate()
 reg=jf('stack_resource_registry');w=e.Workload(FINAL,SRCGPU);kv=csvf('kv_cache_mapping')
 out=[];hand=[];t=time.perf_counter()
 tm.Fabric=Sink;Bus.offer=offer
 for case in (['K1','K2'] if part=='train' else ['K3','K5','K6'] if part=='blind' else ['K1']):
  if level=='detail' and case!='K1':continue
  mode='normal' if part in ('train','blind') else part
  link=dict(K1='reference',K2='optimistic',K3='conservative',K5='reference',K6='optimistic')[case]
  if kind=='exp':expert(case+'-00',link,mode,7 if mode=='normal' else 1)
  else:attention(case+'-00',link,mode,dict(K1=[0],K2=[0],K3=[0,2],K5=[0,2,4,6],K6=[0,2,4,6])[case],dict(K1=3,K2=2,K3=3,K5=1,K6=1)[case] if mode=='normal' else 1)
  write(prefix+'.csv',out);write(prefix+'_acks.csv',hand)
 save(prefix+'_cost.json',dict(seconds=time.perf_counter()-t,tasks=len(out)))
