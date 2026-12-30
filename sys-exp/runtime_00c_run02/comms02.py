from common02 import *
from multi_stack_runtime import Stacks
from links import Link,CommunicationAdapter
from endpoint import Slot,pack
import struct
def cases():
 registry=jf('stack_resource_registry')
 logs=[];summary=[];deadlines=[]
 for name,cfg in conf('communication_scenarios.yaml').items():
  m=Stacks();link=Link(m);link.a=CommunicationAdapter(registry,dict(cfg,endpoint_B=2048))
  def send(path,n,label,addr,off=0,extra=bytes(16)):
   i=len(logs);u=str(i);h=struct.pack('<4I16s',i,ord(path),off,n,extra)
   assert len(h)==32 and n%32==0 and len(extra)==16
   link.transfer(u,path,addr,n,'test',0,0,label)
   r=link.records[-1]
   assert r['wire_B']==n+32 and r['finish_ps']==m.now and len(link.records)==i-localbase+1
   logs.append(dict(scenario=name,probe=label,offset_B=off,header=h.hex(),**{k:r[k] for k in ['uid','path','address','logical_B','wire_B','start_ps','queue_ps','setup_ps','transfer_ps','completion_ps','sync_ps','finish_ps']},local_visible_ps=None))
   return m.now
  localbase=len(logs)
  page=j('att_streaming_kv_tests')['page'];a=int(page['start']);st=int(page['stack_id'])
  assert st==0 and a==1<<28
  for i in range(512):
   addr=a+32*i;end=send('B',32,'A1',addr,32*i)
   assert not m.libs[st].version(addr)
   r=m.probe(st,f'write/{i}',[(1,addr,True,32)])[0]
   assert r['generated_ps']>=end and r['visible_ps']<=m.now and m.libs[st].version(addr)==1
   logs[-1]['local_visible_ps']=r['visible_ps']
  assert all(m.libs[st].version(a+32*i)==1 for i in range(512))
  for k,total,part in [('A2-Q',8192,2048),('A2-K',1024,32),('A2-V',1024,32)]:
   for off in range(0,total,part):send('B',part,k,a,off)
  # Packet service only for unresolved I/O. Never append these probes into a layer latency.
  for i in range(32):send('C',512,'A3',a,i*512)
  rec=j('native_exp_row')['records'][0];assert rec['stack']==0 and rec['slice']==3
  dest=rec['slice']<<28;q=Slot()
  d=pack([0,0,0,0,35,0,3,1,0,rec['tokens'][0],0,0,0,1,0,0])
  assert q.request(d);arrived=bytearray()
  for i in range(8):
   q.send('D',i*512,512)
   send('D',512,'E2-input',dest,i*512,d[16*i:16*i+16] if i<4 else bytes(16))
   if i<4:arrived.extend(bytes.fromhex(logs[-1]['header'])[16:])
   q.ack(q.fragment)
  assert arrived==d;q.compute()
  for i in range(32):
   q.send('E',i*256,256);send('E',256,'E2-output',dest,i*256);q.ack(q.fragment)
  q.finish();assert not q.live
  m.engine.validate(len(m.uids),serial=True)
  src=logs[localbase:];assert len(src)==652
  for label in sorted({r['probe'] for r in src}):
   g=[r for r in src if r['probe']==label]
   summary.append(dict(scenario=name,scope='SENSITIVITY_ONLY',GB_s=round(32000/(cfg['tCK_ps']*cfg['nBL']*cfg['service_multiplier']),3),probe=label,fragments=len(g),wire_B=sum(r['wire_B'] for r in g),link_service_ps=sum(r['finish_ps']-r['start_ps'] for r in g),native_write_barrier_ps=sum(r['local_visible_ps']-r['finish_ps'] for r in g) if label=='A1' else None,owner='one B3 link, DRAM S0 local only',native_refresh_during_fixture=m.results()[0]['refresh']))
  # Replay fixed original releases. If a slot is still busy this is a violation, never buffer the next payload off-book.
  def deadlines_for(path,label,items):
   adapter=CommunicationAdapter(registry,cfg);free=0
   for i,(release,slot,nextuse) in enumerate(items):
    start=max(free,release);adapter.advance_system_time(start)
    free=adapter.submit_transfer(str(i),path,a if path=='C' else dest,512 if path=='C' else 256,32)
    adapter.advance_system_time(free);r,=adapter.poll_completed_transfers()
    deadlines.append(dict(scenario=name,scope='counterfactual deadline test only',probe=label,slot=slot,producer_ready_ps=release,wait_ps=start-release,optimistic_ACK_ps=free,next_reuse_ps=nextuse,violation=bool(nextuse is not None and free>nextuse)))
  obs=data('att_credits')
  for ep in sorted({x['epoch'] for x in obs},key=int):
   v=[x for x in obs if x['epoch']==ep];starts=[];items=[]
   for x in v[::-1]:
    slot=int(x['slot']);t=int(x['cycle'])*2000
    if x['event']=='CREDIT_ALLOCATE':starts.append((slot,t))
    else:items.append((t,slot,next((t1 for s,t1 in reversed(starts) if s==slot),None)))
   assert len(items)==32;deadlines_for('C','A3-'+ep,sorted(items))
  exp=[r for r in data('native_gather') if r['operation']=='output_collection']
  deadlines_for('E','E2',[(int(r['end_cycle'])*1000,0,int(exp[i+1]['start_cycle'])*1000 if i+1<len(exp) else None) for i,r in enumerate(exp)])
 write('communication_fragments.csv',logs);write('communication_sensitivity.csv',summary);write('return_slot_deadlines.csv',deadlines)
 save('communication_closure.json',dict(decision='NO_GO',mode='A',grade='SENSITIVITY_ONLY',fragment_probes=len(logs),deadline_misses={name:{p:sum(r['violation'] for r in deadlines if r['scenario']==name and r['probe'].startswith(p)) for p in ['A3','E2']} for name in conf('communication_scenarios.yaml')},scope='A1 stop-and-wait S0 visible before next send. A2/A3 and E2 service stimuli only. Reuse tests use earliest isolated completion including B3 sync and actual local releases. No hidden delayed consumer queue. 32 B header includes descriptor chunks on D.',limitations=['B3 owns shared GPU, CA/DQ/TSV/base/staging reservation. Native owns ACT/PRE/refresh/local. No physical CA injection or refresh contention feedback','unmeasured acceptance/consumption and ACK transport, no GPU operation rebilling','output credit free at local callback. Last fragment has no following reuse deadline. No proof of end-barrier retention.']))
if __name__=='__main__':cases()
