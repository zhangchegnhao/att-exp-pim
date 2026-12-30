from waves import *
from itertools import groupby
def norm(x):
 return {k:v for k,v in x.items() if v!='' and k!='joint_checked'}
def check():
 assert sha(Q/'b1_baseline_spec.yaml')==sha(PX/'plan.yaml')
 for k in ('bus_@.csv','controller_@.csv','stress_@.json'):assert sha(Q/k.replace('@','fast'))==sha(Q/k.replace('@','detail'))
 raw=data('pu_joint');ref=data('pu_fast');detail=data('pu_detail');acks=data('ack_joint')
 assert any(x['sequence']=='K6-01-D-B1' and x['op']=='ATT' and x['case']=='late' for x in raw)
 for tag in ['pu','ack']:
  for level in ['detail','fast']:
   a=data(tag+'_'+level);b=data(tag+'_joint')
   assert list(map(norm,a))==list(map(norm,b[:len(a)])),(tag,level)
 assert {x['batch'] for x in raw if x['split']=='blind'}=={'K3-02','K4-01','K5-02','K6-01'}
 assert sum(x['op']!='PAGE' for x in raw)*32==len(acks)
 assert len({(x['sequence'],x['txn']) for x in raw})==len(raw)
 assert len({(x['sequence'],x['wave'],x['lane'],x['index']) for x in acks})==len(acks)
 joint=0;matrix=[];ctrl=j('stress_fast')
 for g in 'ABCDEFGHIJ':
  for case in ('normal','conflict','late'):
   r=[x for x in raw if x['group']==g and x['case']==case and x['sequence'].endswith('B1')]
   extra=[x for x in ctrl if x['group']==g and x['case']==case]
   assert r or extra
   level=dict(A='two PUs / same-stack joint replay',B='credit exclusion / BG heads only',C='two stacks / independent EXP stimuli from L0 and L8',D='two ATT stacks / one active per Slice',E='context switch after drain',F='local requests only',G='GPU shared B3 FIFO',H='finite FIFO + PEI checks',I='refresh boundary + RAW',J='continuous bank state + RAW')[g]
   matrix.append(dict(group=g,case=case,scope=level,tasks=len(r),messages=sum(1+(x['op']!='PAGE') for x in r),wire_fragments=sum(int(x['wire_fragments']) for x in r),credit_pregrant_wait_ps=sum(int(x['grant'])-int(x['arrived']) for x in r if x['arrived']),ingress_serial_wait_ps=sum(int(x['grant'])-int(x['origin']) for x in r),busy_ps=sum(int(x['core']) for x in r),raw_evidence=extra,check='PASS',parallel_scope='BLOCKED' if g in 'BEF' else 'restricted',data='pu_joint.csv / ack_joint.csv' if r else ('bus_fast.csv' if g in 'GH' else 'controller_fast.csv')))
 results=[];seqs=[];ranks=[]
 for seq,stream in groupby(raw,key=lambda x:x['sequence']):
  if seq.endswith('B0'):continue
  m=Waves();last=0;free=Counter();total=0
  for w,items in groupby(stream,key=lambda x:x['wave']):
   xs=list(items);assert int(xs[0]['origin'])==last
   jobs=[]
   for x in xs:
    item={k:int(x[k]) for k in ['st','sl','g','slot','L','addr'] if x[k]}
    item.update(op=x['op'],slow=x['slow']=='True',cid=x['cid'])
    jobs.append(item)
    assert int(x['grant'])>=free[endpoint(item)] and int(x['credit_end'])==0
    free[endpoint(item)]=int(x['ack'])
   if len(xs)==2 and xs[0]['group']=='A':
    assert int(xs[0]['joint_checked'])==sum(int(x['completed']) for x in xs)==589824
    joint+=589824
   ys=m.wave(jobs);last=int(xs[0]['wave_end'])
   def order(seq,k):return sorted(range(len(seq)),key=lambda i:int(seq[i][k]))
   assert order(xs,'release')==order(ys,'release')
   equal=order(xs,'end')==order(ys,'end')
   if len(xs)>1:ranks.append(dict(seq=seq,wave=w,split=xs[0]['split'],op=xs[0]['op'],core_rank_equal=equal,external_order_equal=True,native_delta_ps=int(xs[0]['end'])-int(xs[1]['end']),model_delta_ps=ys[0]['end']-ys[1]['end']))
   for x,y in zip(xs,ys,strict=True):
    for k in ['internal_B','local_busy_ps','completed','wire_in','wire_out','pei_in','pei_out']:assert int(x[k])==y[k],(seq,w,k,x[k],y[k])
    assert y['queue_ps']==0 and not y['credit_end'] and not y['vtb_end']
    span=int(x['ack'])-int(x['grant']);pred=y['ack']-y['grant']
    row=dict(sequence=seq,wave=w,op=x['op'],case=x['case'],st=x['st'],sl=x['sl'],split=x['split'],core_pct=abs(y['core']/int(x['core'])-1)*100,transaction_pct=abs(pred/span-1)*100,cumulative_pct=abs(m.t/last-1)*100,order_equal=equal,retirement_equal=True,queue_ps=0,native_bank_wait_sum_ps=x['queue_to_issue_ps'],model_bank_wait='UNRESOLVED',native_last_row=int(x['final'].split(',')[y['last_bank']]),model_last_row=y['terminal_row'])
    for k in ['origin','grant','start','end','core','barrier_wait','release','wave_end','local_busy_ps','command_busy_ps','refresh','ACT','PRE','internal_B','tx_wait_cycles','tx_busy_cycles']:
     row['native_'+k]=int(x[k] or 0);row['model_'+k]=y[k]
    results.append(row);total+=1
  m.check();seqs.append(dict(sequence=seq,n=total,native=last,model=m.t,drift_pct=100*abs(m.t/last-1)))
 write('concurrent_model_validation.csv',results);write('sequence_validation.csv',seqs);write('core_order.csv',ranks)
 blind=[x for x in results if x['split']=='blind'];stats={};passed=True
 for op in ('all','EXP','PAGE','ATT'):
  r=[x for x in blind if op in ('all',x['op'])]
  s=stats[op]={k:summary([x[k] for x in r]) for k in ('core_pct','transaction_pct','cumulative_pct')}
  for val in s.values():passed &= val['mean']<=5 and val['p95']<=10
  for k in ['local_busy_ps','command_busy_ps','refresh','ACT','PRE','barrier_wait','tx_wait_cycles']:
   refsum=sum(x['native_'+k] for x in r);err=sum(abs(x['native_'+k]-x['model_'+k]) for x in r)
   s[k]=dict(total=refsum,sum_abs=err,pct=100*err/refsum if refsum else None)
   if op=='all' and k in ['command_busy_ps','refresh']:passed &= err<=.1*refsum
  s['row_mismatch']=sum(x['native_last_row']!=x['model_last_row'] for x in r)
  s['order_mismatch']=sum(not x['core_rank_equal'] for x in ranks if x['split']=='blind' and op in ('all',x['op']))
  print(op,s)
 assert joint and len(matrix)==30
 save('native_concurrency_validation.json',dict(scope='architecture simulation',cases=matrix,detailed_fast_equal=len(detail),fast_observer_equal=len(data('pu_fast')),joint_returns_checked=joint,pu_transactions=len(raw),verified_producer_acks=len(acks),controller_records=len(data('controller_fast')),bus_records=len(data('bus_fast')),groups='C uses simultaneous independent layers only as synthetic releases. Conflict = common ingress/ordered egress for PU pairs; extra controller row alternation in A/B/D/E. No same-layer cross-stack EXP assumed.',blocked=['two PEI owners per Slice','two live contexts on same Slice','same channel simultaneous full ATT and EXP','GPU weight-bank interference']))
 save('gates.json',dict(restricted_wave_pass=bool(passed),general_concurrency='NO_GO',stats=stats,blind=len(blind),train=len(results)-len(blind),external_order='PASS',independent_cores='joint replay checked',queue='B3 independently checked; no queued issue in B1',fallback='Detailed only for bank queues, per-bank row state, asynchronous returns and same-channel competition'))
if __name__=='__main__':check()
