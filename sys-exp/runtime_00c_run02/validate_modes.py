from common02 import *
def run():
 files=['att_credits.csv','exec.json','mixed.json','native_contexts.json','att_page_writes.csv','att_streaming_kv_tests.json','att_output_events.csv','att_queries.csv','multi_stack_timing_validation.json','refresh_and_resource_tests.json','global_clock_validation.json','persistent_dram_state_tests.json']
 hashes={}
 for name in files:
  a,b=(sha(Q/(m+'_'+name)) for m in ('detailed','fast'))
  assert a==b,name
  hashes[name]=a
 for name in ['logging','profile','meter']:assert j('plain_exec')==j(name+'_exec')
 v=[];speed=[]
 def row(case,unit,a,b,mac,key,access):
  assert a==b
  v.append(dict(case=case,unit=unit,finish_ps=a,fast_finish_ps=b,abs_error_ps=abs(b-a),relative_error_pct=100*abs(b-a)/a,accesses=access,MACs=mac,ordered_completion='MATCH',observed_state='MATCH',evidence=key))
 def host(case,x,y):
  speed.append(dict(case=case,detailed_s=x,fast_s=y,host_speedup=x/y,scope='single paired wall measurement; not hardware'))
 profiles=sum([data(x+'_profile') for x in ['plain','profile','meter','logging','detailed','fast']],[])
 for i,(a,b) in enumerate(zip(j('detailed_exec'),j('fast_exec'),strict=True)):
  for r,s in zip(a['group']['records'],b['group']['records'],strict=True):
   row(['K1-46','K6-prefix'][i],r['offset'],r['finish_ps'],s['finish_ps'],r['MACs'],'exec',r['returns'])
  host(['K1-46','K6-prefix'][i],*[float(data(m+'_profile')[i]['wall_s']) for m in ('detailed','fast')])
 for a,b in zip(j('detailed_native_contexts')['records'],j('fast_native_contexts')['records'],strict=True):
  row('K3-ATT',a['uid'],a['finish_ps'],b['finish_ps'],a['macs'],'native_contexts',a['dram_completed'])
 for case,k in [('K3-ATT','att_ns'),('mixed','mixed_ns')]:
  host(case,*[j(m+'_host')[k]*1e-9 for m in ['detailed','fast']])
 for i,(a,b) in enumerate(zip(j('detailed_mixed')['timeline'],j('fast_mixed')['timeline'],strict=True)):row('mixed',i,a['end_ps'],b['end_ps'],0,'mixed',128)
 write('fast_mode_validation.csv',v);write('simulator_wallclock_speedup.csv',speed)
 write('simulator_runtime_profile.csv',profiles)
 save('detailed_fast_equivalence_tests.json',dict(status='PASS',evidence_equal_sha256=hashes,units=len(v),independent_checks=['all 6144 visible rows after both EXP groups and mixed','six clocks, ACT PRE refresh arbitration queue bytes, completion list, idle drift, FIFO peak, tokens, MACs','K3 raw completion statistics, head timing, query, append, A1 versions','2304 request timestamps, versions, UID and wait matched','logged and instrumented baseline identical single row'],scope='publicly observed state and recorded outputs, not a proof for every internal DRAM field',maximum_error_ps=max(x['abs_error_ps'] for x in v)))
 costs=[];c=data('detailed_profile');sec=sum(float(x['wall_s']) for x in c)/48
 for label in ['K1-00','K6-00','K1','K6','all60']:
  rows0=[x for x in table('batch_execution_scope') if label=='all60' or x['batch'].startswith(label)]
  n=sum(int(x['GateUpDown']) for x in rows0)
  costs.append(dict(scope=label,batches=len(rows0),cold_rows=n,weight_returns=n*294912,detailed_host_hours=n*sec/3600,engine_events_legacy_probe=3*n,trace_TB=n*int(data('logging_profile')[0]['trace_B'])/1e12,method='linear wall estimate from 48 local rows; single process, no trace, no other operators, no E2'))
 assert costs[-1]['weight_returns']==1795065348096
 write('full_workload_event_cost_estimate.csv',costs)
 save('fast_mode_readiness.json',dict(decision='CONDITIONAL_GO',mode='EXACT_FAST',passed='recorded local cases only',default='DETAILED_MODE',approximation='NOT_USED',exclusions=['physical E2 and A1-A3','unvalidated settings','full-model timings'],backend_sources={p.name:sha(p) for p in sorted((N/'fast_mode_backend').glob('*')) if p.is_file()}))
 cb=j('callback_overhead_profile');cb.update(native_meter=j('native_cost'),io=j('io_profile'),trace_wall_delta_s=float(data('logging_profile')[0]['wall_s'])-float(data('plain_profile')[0]['wall_s']),uid_cost='add_UID, take_UID, complete_poll include misses and probe cost, Stacks.issue includes EventEngine.issue')
 save('callback_overhead_profile.json',cb)
if __name__=='__main__':run()
