from cutil import *
import re
cap=j('kv_lifecycle_validation')['cases'];batch=rows(Q/'functional_batches.csv')
lines=[]
for x,c in zip(batch,cap,strict=True):
 b,l=jf('workload_schema')['protocol']['cases'][x['batch'][:2]]
 assert c['batch']==x['batch'] and c['contexts']==48*b
 lines.append('|{}|{} × {}|{:,}|{:,}|{:,}|{}|{:,}|'.format(x['batch'],b,l,int(x['nodes']),int(x['cold']),int(x['max_group']),c['contexts'],c['descriptor_peak_B']))
s=(I/'SYS-EXP-00C_report.md').read_text().replace('@BATCHES@',chr(10).join(lines)).replace('@MATCHES@',str(j('deterministic_reproduction')['matches']))
assert len(re.findall('^## [0-9]+[.]',s,re.M))==30
for n in ['communication_protocol_spec.md','mode_a_limitations.md']:shutil.copyfile(I/n,Q/n)
for p in re.findall(r'\]\(([^)]+)\)',s):
 if not p.startswith('source/'):assert (Q/p).exists(),p
assert sum(int(x['cold']) for x in batch)==711123 and j('gpu_latency_coverage_final')['missing_calls']==253016
assert j('runtime_bank_capacity_validation')['EXP_unfunded_B']==189184 and j('experiment_manifest')['tests']==dict(PASS=25,FAIL=1,BLOCKED=8,NOT_VALIDATED=3)
(Q/'SYS-EXP-00C_report.md').write_text(s)
