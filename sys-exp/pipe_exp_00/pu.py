from waves import *
import native3 as v
import multi_stack_runtime as ms
from endpoint3 import Endpoint,DESC,HEAD
from communication_adapter import CommunicationAdapter
import ctypes as ct
a,e=v.a,v.e
level=sys.argv[1]
if level!='detail':v.activate()
if level in ('obs','joint'):v.core.T=TMP/'obsbuild'
ms.TMP=TMP/('instances-'+level)
v.tm.Fabric=v.Sink;v.Bus.offer=v.offer
w=e.Workload(FINAL,SRCGPU);kv=csvf('kv_cache_mapping');reg=jf('stack_resource_registry')
events=[];handoff=[];counter=0
class Native:
 def __init__(self,b,seq):
  self.b=b;self.seq=seq;self.m=e.Stacks();self.views={};self.peis={};self.api=CommunicationAdapter(reg,LINK['reference']);self.credit={}
  self.L=int(next(w.iter_prefill_requests(b))['length'])
  self.uid=0
  if level in ('obs','joint'):
   for lib in self.m.libs:
    lib.snapshot_obs.restype=ct.c_void_p;lib.joint.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_longlong];lib.joint.restype=ct.c_longlong;lib.clear_obs()
 def lane(self,x):return x['lane']
 def move(self,x,direction,t):
  ep=self.peis[endpoint(x)];k=kind(x);n=ep.n if not direction else len(ep.tx)
  path=('DE' if k=='EXP' else 'BC')[direction];desc=self.credit[endpoint(x)]
  for i in range(0,n,512):
   api=self.api;api.advance_system_time(t);self.uid+=1
   end=api.submit_transfer(self.uid,path,(x['st']<<34)+(x['sl']<<28),512,32)
   api.advance_system_time(end);msg,=api.poll_completed_transfers();assert msg['queue_ps']==0
   if direction:ep.emit(ep.uid,i)
   else:ep.receive(HEAD.pack(ep.uid,ord(path),i,512,desc[i//32:i//32+16]),bytes(512))
   t=end+50*CLK[k]
  return t
 def run(self,x,start):
  op=x['op'];sl=x['sl'];st=x['st'];lane=self.lane(x);k=kind(x);d=self.m.select(lane);lib=self.m.libs[lane]
  d.advance(start);before=d.drain();state=lambda:','.join(str(lib.state(sl*16+i)) for i in range(16))
  if level in ('obs','joint'):lib.clear_obs()
  epi=endpoint(x);ep=self.peis.setdefault(epi,Endpoint(k,st,sl))
  x['txn']=self.uid+1;desc=DESC.pack(x['txn'],0,0,0,x.get('expert',0),st,sl,x.get('g',0),*([0]*8))
  n=dict(PAGE=16384,ATT=10240,EXP=4096)[op]
  assert ep.grant(desc,n) and not ep.grant(desc,n);self.credit[epi]=desc
  assert self.move(x,0,x['grant'])+local(k,n)==x['input_ready']<=start;ep.submit(desc)
  v.cap=v.Capture(k,'slow' if x.get('slow') else 'normal')
  z=dict(initial=state(),group=x['group'],bank_group=x.get('g',x.get('addr',0)>>26&3))
  if op=='EXP':
   l,ex=x['layer'],x['expert'];params,_=e.fixture(1)
   pl=e.Residency(params,e.topology(16,4),[((int(r['layer_id']),int(r['expert_id'])),int(r['ecg_id'])) for r in e.cold if int(r['stack_id'])==st and int(r['slice_id'])==sl])
   for h in ['gate','up','down']:
    field=h+'_weight_addresses';assert [t+(sl<<28)+(st<<34) for t in pl.rows[l,ex][field]]==json.loads(w.loc[l,ex][1][field])
   jobs=e.tasks([[ex]],[0],l);jobs[0].update(token_id=x['token'])
   lib.exp_attach(sl<<28,start);world,stats=e.simulate(params,pl,jobs);rec,=world.records
   assert stats['returned']==294912 and stats['macs']==4718592 and stats['allocated_peak_bytes']<=256
   d.advance(start+rec['end']*1000)
   z.update(mac_cycles=stats['mac_busy_cycles'],supply_cycles=stats['weight_supply_stall_cycles'],macs=stats['macs'])
  else:
   cid=x['cid']
   if cid not in self.views:
    rr=[r for r in kv if r['kv_context_id']==cid];assert len(rr)==8
    proxy=a.Mapped(d);ctx=a.Context.__new__(a.Context);ctx.domain=proxy
    dev=ctx.dev=a.InitializeAttDRAM(a.AttDRAMWorkload(32,4,self.L),a.A,{'capacity':d.bounds[1]},fast=False)
    dev.AllocateKVCache();assert dev.strategy=='Extended-M6'
    ctx.mem=dev.d=dev.buf.d=a.Local(proxy,dev.h,sl<<28)
    proxy.spans={int(r['start'])>>24&15:(int(r['start'])%(1<<34),int(r['stop'])%(1<<34)) for r in rr}
    self.views[cid]=ctx
   ctx=self.views[cid];dev=ctx.dev;mem=ctx.mem;assert not dev.buf.active
   if op=='PAGE':
    ext=dev.plan.extents[x['idx']];page=a.Page(dev.w,*ext);ix=ext[2]
    dev.buf.now=start//mem.pu;mem.origin=start;mem.step=0
    for flag in [False,True]:dev.buf.command(a.writes(page,flag,range(ix*32,(ix+1)*32)),'prompt')
    assert len(set(r['physical'] for r in mem.history))==512
    x['addr']=min(r['physical'] for r in mem.history);d.advance(dev.buf.now*mem.pu)
    z['bank_group']=x['addr']>>26&3
   else:
    info,rr=ctx.task(append=True)
    written={r['physical']:r for r in rr if r['wr']}
    seen={r['physical'] for r in rr if not r['wr'] and r['physical'] in written and r['issue_ps']>=written[r['physical']]['visible_ps']}
    assert len(written)==len(seen)==32 and info['vtb_bypass']==1024 and dev.w.length==x['L']
    dev.buf.now=dev.now;dev.buf.drain();dev.now=dev.buf.now;d.advance(dev.now*mem.pu);dev.ReleaseContext(False)
    assert not dev.buf.active and not any(dev.buf.pages.values())
    dev.descriptors=a.meta(dev.w,dev.plan,dev.h);z.update(raw=len(seen),bypass=info['vtb_bypass'],macs=info['macs'])
   mem.history.clear()
  ep.consumed(ep.uid,True)
  if op!='PAGE':
   z.update(v.cap.check())
   for ev in v.cap.events:
    handoff.append(dict(sequence=self.seq,wave=x['wave'],lane=lane,**ev))
    ep.offer(ev['index'],bytes(ep.seg));ep.commit(ev['index'])
  post=d.drain();z.update(final=state(),core=d.now-start,**{h:post[h]-before[h] for h in ['completed','internal_B','ACT','PRE','refresh','command_busy_ps','local_busy_ps','queue_to_issue_ps','arbitration_ps']})
  assert z['completed']*32==z['internal_B'] and z['core']>0
  return z
 def join(self,out,t):
  joint=0
  if level in ('obs','joint') and len(out)==2 and out[0]['st']==out[1]['st']:
   lib=self.m.libs[5];ptr=[self.m.libs[self.lane(x)].snapshot_obs() for x in out]
   joint=lib.joint(*ptr,t)
   assert joint==sum(x['completed'] for x in out),(joint,out)
   for x in out:
    self.m.select(x['lane']).advance(t)
    assert all(lib.state(i)==self.m.libs[x['lane']].state(i) for i in range(x['sl']*16,x['sl']*16+16))
   self.m.select(5).drain()
  for x in out:x.update(joint_checked=joint)
 def close(self,out):
  for x in out:
   ep=self.peis[endpoint(x)]
   if x['op']!='PAGE':assert self.move(x,1,x['return_start'])==x['ack']
   assert not ep.grant(self.credit[endpoint(x)],ep.n)
   ep.ack(ep.uid,0);assert ep.state=='FREE' and ep.issued==ep.released
   x.update(batch=self.b,sequence=self.seq,split='train' if self.b=='K3-01' else 'blind',credit_end=0,wire_fragments=(ep.n+(len(ep.tx) if x['op']!='PAGE' else 0))//512)
   events.append(x)
  assert not self.api.pending
def run(b,kind0,serial=False):
 seq=b+'-'+kind0+('-B0' if serial else '-B1')
 engine=Native(b,seq);clk=Waves(engine);idx=0
 def wave(jobs,group,case):
  nonlocal idx
  for part in ([[x] for x in jobs] if serial else [jobs]):
   for x in part:x.update(wave=idx,case=case,group=group,slow=case=='late')
   result=clk.wave(part);engine.close(result);idx+=1
 if kind0 in ['A','C','B']:
  def sel(l,sl,lane):
   items=[]
   for r in w.get_expert_dispatch(b,0,l).to_pylist():
    if not r['cold']:continue
    ex=r['expert_id'];p=w.loc[l,ex][1]
    if int(p['slice_id'])==sl:items.append(dict(op='EXP',lane=lane,layer=l,st=int(p['stack_id']),sl=sl,g=int(p['ecg_id']),slot=int(p['slot']),expert=ex,token=r['original_token_indices'][0]))
   return sorted(items,key=lambda x:x['g'])
  left=sel(0,3,0);right=sel(8 if kind0=='C' else 0,3 if kind0!='A' else 7,0 if kind0=='B' else 1)
  for i in range((8 if b!='K3-01' else 4) if kind0=='A' else 3):
   case=['normal','conflict','late','normal'][i%4]
   x=[t.copy() for t in left if t['g']==i%4][-(i//4)-1 if b!='K3-01' else 0]
   y=[t.copy() for t in right if t['g']==(i+1)%4][-(i//4)-1 if b!='K3-01' else 0]
   if kind0=='B':
    y['arrived']=clk.t;wave([x],'B',case);wave([y],'B',case)
   else:wave([x,y],kind0,case)
 else:
  ids=[0,1] if kind0=='D' else [0,2]
  def att(rid,index,step):
   cid=f'{b[:2]}.R{rid}.L0';rr=[r for r in kv if r['kv_context_id']==cid]
   st,sl=[int(rr[0][k+'_id']) for k in ['stack','slice']]
   k=engine.L//32
   addr=next(int(r['start']) for r in rr if int(r['kv_head'])==3 and int(r['block_first'])==k%2)+k//2*16384
   return dict(op='ATT' if step else 'PAGE',cid=cid,st=st,sl=sl,lane=rid%2,L=engine.L+step,idx=index,addr=addr)
  for i in range(engine.L//8):
   jj=[att(r,i,0) for r in ids]
   if kind0=='D':wave(jj,'D','prompt')
   else:
    for x in jj:wave([x],'E','prompt')
  for i,case in enumerate(['normal','conflict','late']+(['normal']*12 if b=='K3-02' and not serial else []),1):
   jj=[att(r,0,i) for r in ids]
   if kind0=='D':wave(jj,'D',case)
   else:
    for x in jj:x['arrived']=jj[0].get('arrived',clk.t);wave([x],'E',case)
 clk.check();assert sum(ep.issued for ep in engine.peis.values())==sum(x['sequence']==seq for x in events)
 print(level,seq,idx,clk.t,flush=True)
 write('pu_'+level+'.csv',events);write('ack_'+level+'.csv',handoff)
if __name__=='__main__':
 for b in (['K3-01','K3-02','K4-01','K5-02','K6-01'] if level in ('obs','joint') else ['K3-01']):
  for k in (['A','D','B','C','E'] if b=='K3-01' and level!='detail' else ['A','D']):run(b,k)
  if level in ('obs','joint') and b=='K3-02':
   for k in ['A','D']:run(b,k,True)
