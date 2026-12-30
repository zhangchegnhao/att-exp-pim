from cutil import *
from multi_stack_runtime import Stacks
from links import Link
from att_port import Context,Local,InitializeAttDRAM,AttDRAMWorkload,A
from att_dram.integrated.execution import Page,writes,meta
from workload_adapter import Workload
class Mapped:
 """Virtual extent check remains in original Context. The domain only sees physical offsets."""
 def __init__(self,d):self.domain=d
 def __getattr__(self,k):return getattr(self.domain,k)
 def batch(self,ops,at):
  physical=[]
  for p,v,w,n in ops:
   b=v>>24&15;lo,hi=self.spans[b];addr=lo+v%(1<<24)
   assert p==1 and addr+32<=hi and addr>>24&15==b
   physical.append((p,addr,w,n))
  out=self.domain.batch(physical,at)
  for r,(_,v,w,n),(_,addr,_,_) in zip(out,ops,physical,strict=True):
   assert r['address']==addr and r['version']>0,(r,self.spans)
   r.update(physical=addr,address=v)
  return out
def run(batch,ids,sequence,l=0,after_return=None):
 w=Workload(FINAL,SRCGPU);req=list(w.iter_prefill_requests(batch))
 length=int(req[0]['length']);m=Stacks();link=Link(m)
 spans=csvf('kv_cache_mapping');state={};log=[];raws=[];areas=[];ctx=None
 for rid in ids:
  key=f'{batch[:2]}.R{rid}.L{l}';rr=[x for x in spans if x['kv_context_id']==key]
  st=int(rr[0]['stack_id']);sl=int(rr[0]['slice_id']);base=sl<<28
  assert len(rr)==8 and all(int(r['slice_id'])==sl and int(r['stack_id'])==st for r in rr)
  mapping={int(r['start'])>>24&15:(int(r['start'])%(1<<34),int(r['stop'])%(1<<34)) for r in rr}
  assert all(end<=lo or start>=hi for lo,hi in areas for start,end in mapping.values())
  areas.extend(mapping.values())
  if ctx is None:
   d=m.select(st);proxy=Mapped(d);ctx=Context.__new__(Context);ctx.domain=proxy
   a=ctx.dev=InitializeAttDRAM(AttDRAMWorkload(32,4,length),A,{'capacity':d.bounds[1]},fast=False)
   a.AllocateKVCache();assert a.strategy=='Extended-M6'
   mem=ctx.mem=a.d=a.buf.d=Local(proxy,a.h,base)
  assert d is m.select(st) and base==mem.base and not a.buf.active
  proxy.spans=mapping;state[rid]=(key,a.w,a.plan,mapping,req[rid]['request_id'])
  for ext in a.plan.extents:
   page=Page(a.w,*ext);k=ext[2]
   # One layout-D page per packet. Consume before granting another staging slot.
   name=key+f'/KV/{page.kv}/{k}'
   link.transfer(name,'B',(st<<34)+base,16384,req[rid]['request_id'],l,[k*32,k*32+31],key)
   d=m.select(st);a.buf.now=align(d.now,mem.pu)//mem.pu;mem.origin=d.now;mem.step=0
   for v in [False,True]:a.buf.command(writes(page,v,range(k*32,(k+1)*32)),'prompt')
   m.complete(name+'/store',st,'MEM_WRITE',a.buf.now*mem.pu,'prompt KV')
  assert len(mem.history)*32==length*2048
  mem.history.clear()
 if not sequence:
  # Same-slice append barrier, write back VTB, recover both snapshots, then GQA.
  for step in [1,2]:
   saved={}
   for rid in ids:
    key,a.w,a.plan,proxy.spans,request=state[rid];uid=f'{key}/{step}'
    link.transfer(uid+'/B','B',(st<<34)+base,10240,request,l,a.w.length,key)
    m.select(st);a.now=align(d.now,mem.pu)//mem.pu;d.advance(a.now*mem.pu)
    mem.origin=d.now;mem.step=step;a.AppendKV()
    assert a.buf.active and a.w.length==length+step
    a.buf.now=a.now;a.buf.drain();a.now=a.buf.now;d.advance(a.now*mem.pu)
    assert not a.buf.active and not a.buf.spilled
    saved[rid]={r['physical']:r['visible_ps'] for r in mem.history if r['wr']}
    assert len(saved[rid])==544
    mem.history.clear();state[rid]=(key,a.w,a.plan,proxy.spans,request)
    m.complete(uid+'/append',st,'KV_APPEND',d.now,'Append and flush')
    a.phase='resident'
   for rid in ids:
    key,a.w,a.plan,proxy.spans,request=state[rid];uid=f'{key}/{step}'
    m.select(st);a.descriptors=meta(a.w,a.plan,a.h);z,rr=ctx.task(append=False)
    hits={r['physical'] for r in rr if r['physical'] in saved[rid] and r['issue_ps']>=saved[rid][r['physical']]}
    assert hits==set(saved[rid]) and a.w.step==step
    a.ReleaseContext(False);m.complete(uid+'/compute',st,'ATT_EXEC',d.now,'GQA after restore')
    link.transfer(uid+'/C','C',(st<<34)+base,16384,request,l,a.w.length-1,key)
    mem.history.clear();raws.append(dict(uid=uid,RAW=len(hits),descriptor=a.descriptors,**z))
  m.engine.validate(len(m.uids),serial=True)
  return dict(status='PASS',records=raws,timeline=m.timeline(),stats=m.results(),messages=link.records)
 for rid in sequence:
  key,a.w,a.plan,proxy.spans,request=state[rid]
  step=a.w.step+1;prev=a.w.length;uid=f'{key}/{step}'
  t=next(x for x in w.tokens if x['batch_id']==batch and x['request_id']==request and int(x['step'])==step)
  assert prev==int(t['context'])-1 and not a.buf.active and a.phase=='resident'
  link.transfer(uid+'/B','B',(st<<34)+base,10240,request,l,prev,key)
  m.select(st);before=d.stats();z,rr=ctx.task(append=True)
  assert z['vtb_bypass']>0 and not z['pending'] and a.w.length==prev+1
  written={r['physical']:r for r in rr if r['wr']}
  seen={r['physical'] for r in rr if not r['wr'] and r['physical'] in written and r['issue_ps']>=written[r['physical']]['visible_ps']}
  assert len(seen)==len(written)==32
  a.buf.now=a.now;a.buf.drain();a.now=a.buf.now;d.advance(a.now*mem.pu);a.ReleaseContext(False)
  assert not a.buf.active and not any(a.buf.pages.values()) and not a.buf.spilled
  a.descriptors=meta(a.w,a.plan,a.h);assert a.descriptors==408+64*math.ceil(a.w.length/32)
  state[rid]=(key,a.w,a.plan,proxy.spans,request)
  m.complete(uid,st,'ATT_EXEC',d.now,'Append + GQA + drain')
  log.append(dict(uid=uid,request=request,stack=st,slice=sl,previous=prev,**z,descriptor_B=a.descriptors,drain_end_ps=d.now,total_internal_B=d.stats()['internal_B']-before['internal_B']))
  raws.append(dict(uid=uid,drained=True,key_RAW_lines=len(seen),value_bypass_B=z['vtb_bypass'],min_address=min(r['physical'] for r in rr),all_reads_versioned=True))
  mem.history.clear()
  link.transfer(uid+'/C','C',(st<<34)+base,16384,request,l,prev,key)
  print(uid,z['L'],m.now,flush=True)
  if after_return:after_return(m,link,w,step,l)
 m.engine.validate(len(m.uids),serial=True)
 assert all(r[1].step==sequence.count(i) for i,r in state.items())
 state.clear()
 return log,raws,link.records,dict(batch=batch,timeline=m.timeline(),stats=m.results(),released=True,isolated_prefix=True)
if __name__=='__main__':
 runs=[run('K1-00',[0],[0],6),run('K3-00',[0,2],[0,2,0,2]),run('K2-00',[0],[0])]
 write('att_multicontext_timing_results.csv',[r for a,_,_,_ in runs for r in a])
 write('native_att_messages.csv',[r for _,_,a,_ in runs for r in a])
 save('att_context_switch_tests.json',dict(status='PASS',scope='one physical PU per diagnostic; distinct persistent K3 pages',runs=[a[-1] for a in runs]))
 save('att_kv_append_visibility_tests.json',dict(status='PASS',checks=[r for _,a,_,_ in runs for r in a]))
