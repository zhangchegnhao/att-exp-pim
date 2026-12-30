from common02 import *
import subprocess
def run():
 a,b=Q/'before',Q/'after'
 assert {x.name for x in a.iterdir()}=={x.name for x in b.iterdir()}
 assert all(sha(p)==sha(b/p.name) for p in a.iterdir())
 assert (a/'head').read_text().strip()==prev('historical_source_protection')['head']
 for key in ['head','files.sha256','tracked.diff','status']:assert sha(a/key)==prev('historical_source_protection')['files'][key],key
 for r in [A1,FINAL,G,OLD_TMP,I,Z]:assert any(str(r)+'/' in line for line in (a/'protected.sha256').read_text().splitlines())
 assert subprocess.check_output(['git','status','--porcelain'])==(a/'status').read_bytes()
 # Catch changes after the final hash scan began, including any runtime-probe overlap.
 late_checks=0
 for source in ('files.sha256','protected.sha256'):
  for line in (b/source).read_text().splitlines():
   ref,path=line.split('  ',1);p=Path(path)
   if p.stat().st_ctime_ns>=(b/'head').stat().st_mtime_ns:
    assert sha(p)==ref,path
    late_checks+=1
 long=j('long_group_diagnostic');v=data('long_local_exp');assert len(v)==long['returned']==2226
 assert sha(Q/'long_local_exp.csv')==long['records_sha256']
 from workload_adapter import Workload
 w=Workload(FINAL,SRCGPU)
 x=next(a for a in w.get_expert_dispatch('K6-00',0,31).to_pylist() if a['expert_id']==26)
 assert [json.loads(r['tokens'])[0] for r in v]==x['scatter_indices']
 for i,r in enumerate(v):
  assert int(r['offset'])==i and int(r['returns'])==294912 and int(r['MACs'])==4718592 and int(r['fifo_peak_B'])<=256
  assert int(r['start_ps'])<int(r['finish_ps']) and (not i or int(v[i-1]['finish_ps'])<=int(r['start_ps']))
 assert sum(s['completed'] for s in long['domains'])==long['totals']['returns']==294912*2226
 assert all(s['pending']==0 and s['accepted']==s['completed'] for s in long['domains'])
 reg=j('regression_results');reg['run02'].update(long_local_rows_once=2226,repeat_protocol_groups=[46,2226,2903],scope='original Link stimulus and one credit in native stress. Protocol separately repeated. No E2 system timing.')
 save('regression_results.json',reg)
 save('source_protection.json',dict(status='PASS',before_after_equal=True,post_run_ctime_rehashes=late_checks,head=(a/'head').read_text().strip(),historical_untracked=(a/'status').read_text().splitlines(),repository_files=len((a/'files.sha256').read_text().splitlines()),protected_files=len((a/'protected.sha256').read_text().splitlines()),hashes={p.name:sha(p) for p in a.iterdir()},run01_checksum_verified_twice=sha(A1/'artifact_checksums.sha256'),sources=j('input_audit')['source'],exclusions='git metadata, .venv, __pycache__ per SYS snapshot. run01, GPU, FINAL, die model evidence and prior rebuilt libraries included in secondary list.'))
if __name__=='__main__':run()
