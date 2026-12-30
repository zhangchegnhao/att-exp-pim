from waves import *
from communication_adapter import CommunicationAdapter
from endpoint3 import Endpoint,DESC
import core,simulate
from fast_mode_backend.adapter import activate
import multi_stack_runtime as ms
level=sys.argv[1]
if level=='fast':activate()
ms.TMP=TMP/('stress-'+level)
m=ms.Stacks();details=[];cases=[];net=[];reg=jf('stack_resource_registry')
def memory(group,case):
 d=m.select(0);lib=m.libs[0];d.__init__('stress','reference')
 A=1<<28;E=3<<28;out=[]
 def probe(ops,delay=0):
  t=d.now;pre=d.drain()
  state={a>>24:lib.state(a>>24) for _,a,_,_ in ops}
  r=d.batch(ops,t);d.advance(d.now+delay);post=d.drain()
  assert len(r)==post['completed']-pre['completed'] and len(set(x['uid'] for x in r))==len(r)
  for z in r:
   b=z['bank'];assert not d.recv(z['uid'])
   details.append(dict(group=group,case=case,sequence=len(out),ch=b//64,bg=b//4,initial=state[b],final=lib.state(b),ack=z['poll_ps']+delay,**z))
  out.append(dict(begin=t,finish=d.now,completed=len(r),**{k:post[k]-pre[k] for k in ['refresh','ACT','PRE','local_busy_ps','command_busy_ps','queue_to_issue_ps','arbitration_ps','rejected']}))
  return r
 late=256000 if case=='late' else 0;conf=case!='normal'
 if group=='I':d.advance(REF-10*d.ck)
 if group=='F':
  ops=[x for i in range(24) for x in [(1,A+32*i,True,32),(2,(E if conf else E+(1<<30))+32*i,False,32)]]
  r=probe(ops,late);w=probe([(1,A,False,32)])
  assert w[0]['version']==1 and w[0]['issue_ps']>=r[0]['visible_ps']
 elif group in ('I','J'):
  r=probe([(1,A,True,32),(1,A,False,32)],late)
  assert r[0]['visible_ps']<=r[1]['issue_ps'] and r[1]['version']==1
  h=probe([(1,A+(1024 if conf else 0),False,32),(1,A,False,32)],late)
  assert h[-1]['version']==1
  if conf:assert out[-1]['PRE']>0
  if group=='I':assert out[0]['refresh']>0
 else:
  # Simultaneous bank heads. No second task granted on the same PEI.
  base=A if group in 'DE' else E;port=1 if base==A else 2
  off=(4<<24) if group in 'BE' else (1<<30)
  ops=[(port,base+(off if i%2 else 0)+(1024*(i//2%2) if conf else 0)+32*(i//4),False,32) for i in range(48)]
  probe(ops,late)
 cases.append(dict(group=group,case=case,kind='controller',intervals=out))
def bus(group,case):
 cfg=LINK['reference'];api=CommunicationAdapter(reg,cfg);late=256000 if case=='late' else 0
 n=2 if case=='normal' else (4 if group=='H' else 8);sent=0;rejected=0
 def send(i):
  sl=(1 if i%2==0 else 3)+(0 if group=='H' else i//2*4)
  path='B' if sl%4==1 else 'D'
  return api.submit_transfer(i,path,sl<<28,512,32)
 for i in range(n):send(i)
 if n>=4:reject(send,n);rejected+=1
 # Exercise a live credit across the full-poll boundary.
 ep=Endpoint('ATT',0,1);desc=DESC.pack(1,0,0,0,0,0,1,*([0]*9))
 assert ep.grant(desc,16384) and not ep.grant(desc,16384)
 first=api.pending[0]['finish_ps'];api.advance_system_time(first+late)
 if rejected:reject(send,n);rejected+=1
 r=api.poll_completed_transfers()
 if rejected:send(n)
 api.advance_system_time(max([api.now]+[x['finish_ps'] for x in api.pending.values()]))
 r+=api.poll_completed_transfers();assert not api.pending and not api.poll_completed_transfers()
 assert [x['uid'] for x in r]==list(range(n+int(bool(rejected))))
 # Compare independent finite FIFO reservation model with the B3 adapter.
 last=0
 for x in r:
  t=max(last,x['arrival_ps']);last=t+fees('ATT',512,'reference')[0]
  assert t==x['start_ps'] and last==x['finish_ps'] and t-x['arrival_ps']==x['queue_ps']
  net.append(dict(group=group,case=case,model_start=t,model_finish=last,model_queue=t-x['arrival_ps'],poll=first+late if last<=first+late else api.now,**x))
 # Finish a separate PEI protocol check with ordered 32 fragments.
 from endpoint3 import HEAD
 for k in range(0,16384,512):ep.receive(HEAD.pack(1,ord('B'),k,512,desc[k//32:k//32+16]),bytes(512))
 ep.submit(desc);reject(ep.ack,1,0);ep.consumed(1,True);assert not ep.grant(desc,16384);ep.ack(1,0)
 assert ep.issued==ep.released==1
 cases.append(dict(group=group,case=case,kind='B3 fragment stress + independent PEI test',admitted=len(r),poll_lag=late,rejections=rejected,max_queue=max(x['queue_ps'] for x in r),credit_end=0))
for group in 'ABDEFGHIJ':
 for case in ['normal','conflict','late']:(bus if group in 'GH' else memory)(group,case)
write('controller_'+level+'.csv',details);write('bus_'+level+'.csv',net);save('stress_'+level+'.json',cases)
