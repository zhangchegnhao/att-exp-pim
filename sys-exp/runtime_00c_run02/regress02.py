from common02 import *
def run():
 hist=prev('regression_results');assert sum(hist['tests'].values())==460 and hist['FINAL']==135
 for k in ('initial','final'):assert sum(v for t,v in hist['tests'].items() if t.startswith(k))==230
 prior=prev('deterministic_reproduction');assert len(prior['sha256'])==prior['matches']==76
 assert all(sha(A1/k)==v for k,v in prior['sha256'].items())
 assert all(sha(FINAL/k)==v for k,v in hist['FINAL_files'].items())
 a=TMP/'repeat'
 hardware_vars=set('callback_overhead_profile.json detailed_host.json detailed_profile.csv fast_host.json fast_profile.csv full_workload_event_cost_estimate.csv io_profile.json logging_profile.csv meter_profile.csv native_cost.json plain_profile.csv profile_profile.csv simulator_runtime_profile.csv simulator_wallclock_speedup.csv'.split())
 hashes={}
 for p in sorted(a.glob('*')):
  if not p.is_file() or p.name in hardware_vars:continue
  assert sha(p)==sha(Q/p.name),p.name
  hashes[p.name]=sha(p)
 assert len(hashes)>=112
 rp=Q/'repeat_host';rp.mkdir(exist_ok=True)
 for k in sorted(hardware_vars):shutil.copyfile(a/k,rp/k)
 for k in ['counts','ffi_calls','internal_returns']:assert j('callback_overhead_profile')[k]==read(a/'callback_overhead_profile.json')[k]
 for d,e in zip(data('simulator_runtime_profile'),rows(a/'simulator_runtime_profile.csv'),strict=True):
  assert all(d[k]==e[k] for k in ['mode','group','rows','returns','engine_issues_delta','simulated_PU_ps','trace_B'])
 for name in ['joint_fixture','native_six_stack_dispatch','communication_runtime_tests','precision_conversion_tests','negative_runtime_tests']:
  assert prev(name)==j(name)
 save('deterministic_reproduction.json',dict(status='PASS',matches=len(hashes),sha256=hashes,excluded='wall, host I/O, RSS, timing estimates and separate long local stress. Independent 2226 protocol and 46-row detailed/fast included.'))
 save('regression_results.json',dict(status='PASS',scope='offline checks including repeated refusals of physical and timing admission, no full timed results',reused=dict(history=hist['tests'],FINAL_files=hist['FINAL'],run01_matches=prior['matches'],run01_file=sha(A1/'regression_results.json'),prior_epochs=prev('historical_source_protection')),run02=dict(independent_hashes=len(hashes),external_resources='no new GPU run',original_exact_reruns=['joint_fixture','native_six_stack_dispatch','communication_runtime_tests','precision_conversion_tests','negative_runtime_tests'],repeat_logical_groups=[46,2226,2903],repeat_detailed_fast_rows=48,repeat_L1='legacy stimulus',repeat_L2_L5='preflight rejection',two_process_host_data='repeat_host/')))
if __name__=='__main__':run()
