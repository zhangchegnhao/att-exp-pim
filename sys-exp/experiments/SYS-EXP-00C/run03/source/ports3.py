from contract import *
from communication_adapter import CommunicationAdapter
from endpoint3 import Endpoint,DESC
from model3 import State
def run():
 records=[];arb=[];b=jf('stack_resource_registry');tested=0
 for sc,cfg in LINK.items():
  for op,n,k,sl in [('PAGE',16384,'ATT',1),('ATT',10240,'ATT',1),('EXP',4096,'EXP',3)]:
   api=CommunicationAdapter(b,cfg)
   t=0;ck=CLK[k];last=Counter();ep=f'S0.D{4 if sl==1 else 6}.Slice{sl}'
   def bill(port,i,len_ps,action):
    nonlocal t
    assert t>=last[port] and len_ps>0
    records.append(dict(scenario=sc,op=op,uid=ep,port=port,i=i,action=action,begin_ps=t,end_ps=t+len_ps))
    t+=len_ps;last[port]=t
   def wire(path,num):
    nonlocal t
    a=t
    for i in range(num//512):
     api.advance_system_time(t);end=api.submit_transfer(path+str(i),path,sl<<28,512,32);api.advance_system_time(end)
     r,=api.poll_completed_transfers();assert r['start_ps']==t and not r['queue_ps']
     # Contract represents serial service demand, not pin-level waveforms.
     if path in 'CE':
      bill('tx',i,16*ck,'read TX');bill('control',i,16*ck,'stage');bill('control',i,ck,'header')
      bill('control',i,16*ck,'drain')
     bill('|'.join(r['resources']),i,r['finish_ps']-r['start_ps'],path)
     if path in 'BD':
      bill('control',i,ck,'decode');bill('control',i,16*ck,'stage');bill('control',i,16*ck,'drain');bill('rx',i,16*ck,'write RX')
     bill('control',i,ck,'ACK commit')
    assert t-a==sum(fees(k,num,sc))
   wire('B' if sl==1 else 'D',n)
   bill('rx',0,local(k,n),'paced reads into original input interface')
   if op!='PAGE':wire('C' if sl==1 else 'E',SIZE[k][1])
   # Actual B3 contention test on shared GPU, CA, DQ, TSV and finite channel queues.
   a=CommunicationAdapter(b,cfg)
   for i in range(4):a.submit_transfer(i,'B',1<<28,512,32)
   reject(a.submit_transfer,4,'D',3<<28,512,32)
   a.advance_system_time(a.pending[0]['finish_ps']);assert len(a.poll_completed_transfers())==1
   a.submit_transfer(4,'D',3<<28,512,32)
   assert a.pending[4]['queue_ps']>0 and a.pending[4]['start_ps']==a.pending[3]['finish_ps']
   arb.append(dict(scenario=sc,case=op,rejected_before_drain=True,retry_wait_ps=a.pending[4]['queue_ps']))
 for kind in ('att','exp'):
  for suffix in ('train','blind','slow','extra'):
   raw=data(kind+'_fast_'+suffix);acks=data(kind+'_fast_'+suffix+'_acks')
   for i in range(0,len(acks),32):
    group=acks[i:i+32];row=raw[int(group[0]['index_in_sequence'])]
    q=Endpoint(kind.upper(),int(row['stack']),int(row['sl']))
    d=DESC.pack(1,0,0,0,0,q.st,q.sl,*([0]*9))
    q.grant(d,int(row['rx']));q.meta[:64]=d;q.state='FULL';q.submit(d);q.consumed(1,True)
    used={};last=0
    for v in group:
     ix=int(v['index']);slot=int(v['slot']);a,s,t=[int(v[k]) for k in ('arrival','start','ack')]
     assert used.get(slot,0)<=a<=s and last<=s<t and t-s==2*q.seg//32
     used[slot]=last=t
     q.offer(ix,bytes([ix+1])*q.seg)
     reject(q.ack,1,0);q.commit(ix);tested+=1
    assert q.state=='RETURN' and q.mask==0xffffffff
    for off in range(0,len(q.tx),512):q.emit(1,off)
    q.ack(1,0)
 m=State(j('state_aware_fit'),'reference');z=m.transact(0,'EXP',0,3)
 reject(m.transact,z['finish']-1,'EXP',0,3);m.vtb=1;reject(m.transact,z['finish'],'ATT',0,1)
 write('port_service_intervals.csv',records);write('endpoint_arbitration.csv',arb)
 save('port_regression.json',dict(status='PASS',wire_intervals=len(records),producer_ACKs_checked=tested,stress_cases=len(arb),rejected=['queue full','pre-ACK retire','overlap','VTB dirty'],scope='single-message exclusive service excluding PU. Native output ledger separately. Queue stress only outside baseline.'))
if __name__=='__main__':run()
