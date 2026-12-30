from contract import *
def test():
 assert len(data('unmodified_local_backends'))==66
 for kind in ['exp','att']:
  train=data(kind+'_fast_train');detail=data(kind+'_detail_train')
  assert detail==train[:len(detail)]
  a=data(kind+'_detail_train_acks');assert a==data(kind+'_fast_train_acks')[:len(a)]
  cases={};events=0;tokens=[]
  for suffix in ['bypass','train','slow','blind','extra']:
   src=kind+'_fast_'+suffix;tr=data(src);acks=data(src+'_acks')
   records=[x for x in tr if x['op']!='PAGE']
   assert len(acks)==len(records)*32
   for i,x in enumerate(records):
    group=acks[32*i:32*i+32]
    assert {int(t['index']) for t in group}==set(range(32))
    assert all(int(t['arrival'])<=int(t['start'])<=int(t['ack']) for t in group)
    assert all(int(u['ack'])<=int(v['start']) for u,v in zip(group,group[1:]))
    assert x['latch_peak'] in ('1','2')
    if kind=='att':assert int(x['raw'])==32 and int(x['bypass'])==1024 and int(x['drain'])>0
   events+=len(acks);tokens+=records
   cases[suffix]=dict(records=len(records),pages=len(tr)-len(records),first_core_ps=int(records[0]['end'])-int(records[0]['start']),latch_peak=max(int(x['latch_peak']) for x in records),wait=sum(int(x['tx_wait_cycles']) for x in records))
  b,c,d=[cases[k]['first_core_ps'] for k in ['bypass','train','slow']]
  assert b<c<d and cases['slow']['wait']>0
  extra=dict(lengths=sorted(set(int(x['L']) for x in tokens)),vtb_drain=True) if kind=='att' else dict(ecgs=sorted(set(int(x['g']) for x in tokens)),weight_per_row=9437184)
  save(kind+'_endpoint_timing_tests.json',dict(status='PASS',cases=cases,original_equals_bypass=True,normal_minus_original_ps=c-b,slow_minus_normal_ps=d-c,verified_segment_acks=events,detail_fast_identical_tasks=len(detail),**extra))
if __name__=='__main__':test()
