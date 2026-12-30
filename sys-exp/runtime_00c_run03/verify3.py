from contract import *
import subprocess
def protect():
 before,after=Q/'before',Q/'after'
 assert {p.name:sha(p) for p in before.iterdir()}=={p.name:sha(p) for p in after.iterdir()}
 for k in ('head','files.sha256','tracked.diff','status'):assert sha(before/k)==prev('historical_source_protection')['files'][k]
 n=0
 for path in ('files.sha256','protected.sha256'):
  for line in (after/path).read_text().splitlines():
   h,name=line.split('  ',1);p=Path(name)
   if p.stat().st_ctime_ns>=(after/'head').stat().st_mtime_ns:
    assert sha(p)==h;n+=1
 assert subprocess.check_output(['git','status','--porcelain'])==(before/'status').read_bytes()
 assert all(sha(Path(k))==v for k,v in j('updated_physical_mapping_validation')['immutable'].items())
 save('source_protection.json',dict(status='PASS',head=(after/'head').read_text().strip(),before_equals_after=True,repo_files=len((after/'files.sha256').read_text().splitlines()),other_files=len((after/'protected.sha256').read_text().splitlines()),late_rehash=n,sha256={p.name:sha(p) for p in before.iterdir()},untracked=(after/'status').read_text().splitlines(),run01=sha(A1/'artifact_checksums.sha256'),run02=sha(A2/'artifact_checksums.sha256'),scope='SYS snapshot excludes .git, .venv, __pycache__. Also compare complete run01/02 outputs, original CPU/GPU inputs, static placement, FINAL and shared libraries.'))
def digest(p):
 if p.suffix=='.json':return hashlib.sha256(json.dumps(read(p),sort_keys=True,separators=(',',':')).encode()).hexdigest()
 return sha(p)
def compare():
 other=TMP/'repeat';hashes={}
 for p in sorted(other.rglob('*')):
  if not p.is_file() or p.name.endswith('_cost.json') or p.name in ['local_simulation_cost.csv','full_simulator_cost.csv']:continue
  k=str(p.relative_to(other))
  assert digest(p)==digest(Q/k),k
  hashes[k]=digest(p)
 for k in ('exp_endpoint_timing_tests.json','att_endpoint_timing_tests.json','exp_tagged_protocol.json','functional_execution_validation_v3.json','state_aware_independent_validation.csv','full_system_timing_validation_v3.json','K6-00_intervals.csv.gz','baseline_timing_results_v3.csv'):assert k in hashes
 assert len(hashes)>85
 save('deterministic_reproduction.json',dict(files=len(hashes),sha256=hashes,rule='canonical sorted compact JSON, other files bytewise. Excludes wall time and output packaging.'))
def check():
 a=j('functional_execution_validation_v3');b=j('full_system_timing_validation_v3');z=j('fast_system_mode_readiness')
 assert a['grants']==a['returned']==929523 and a['nodes']==276213 and a['cold']==711123 and a['scattered']==12929280 and not a['live']
 assert b['totals']['events']==j('independent_ledger_validation')['events']==1165083
 assert len(b['batches'])==6 and len(b['not_run'])==54
 assert len(data('state_aware_calibration'))==339 and len(data('state_aware_independent_validation'))==1989
 assert z['passed'] and j('gpu_package_checks')['targets']['passed']==1304 and j('gpu_package_checks')['holdout']['passed']==7
 assert j('source_protection')['status']=='PASS'
 assert len(data('gpu_missing_shape_parameter_mapping'))==1304 and len(data('K1_exploratory_sensitivity'))==11
 e=read(A2/'regression_results.json')
 assert e['status']=='PASS'
 save('regression_results.json',dict(status='PASS',history=e['reused']['history'],run02=sha(A2/'regression_results.json'),repeat_files=j('deterministic_reproduction')['files'],native_L1_L2_tasks=sum(j(k+'_endpoint_timing_tests')['detail_fast_identical_tasks'] for k in ('att','exp')),tagged_rows=[x['returned'] for x in j('exp_tagged_protocol')['cases']],port_checks=j('port_regression'),events=b['totals']['events'],artifacts=['functional_execution_validation_v3.json','att_context_on_demand_tests.json','synthetic_gqa.json','runtime_capacity_validation_v3.json','fast_system_mode_readiness.json','gpu_package_checks.json','independent_ledger_validation.json','source_protection.json'],scope='run03 only, prior two 230-test epochs verified by provenance'))
if __name__=='__main__':protect();compare();check()
