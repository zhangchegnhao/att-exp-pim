from common02 import *
import ast,re,subprocess
from PIL import Image
def verify():
 expected=(N/'required.txt').read_text().splitlines()
 assert len(expected)==45
 for name in expected:
  if name!='artifact_checksums.sha256':assert (Q/name).stat().st_size>0,name
 for p in Q.glob('*.json'):read(p)
 for p in Q.glob('*.yaml'):yaml.safe_load(p.read_text())
 for p in Q.glob('*.csv'):
  with p.open() as h:
   reader=csv.reader(h);head=next(reader)
   assert len(head)==len(set(head)) and head
   assert all(len(x)==len(head) for x in reader),p
 for p in Q.rglob('*.py'):ast.parse(p.read_text())
 for p in Q.rglob('*.sh'):subprocess.run(['bash','-n',str(p)],check=True)
 for f in Q.glob('*.md'):
  s=f.read_text();assert '§' not in s
  for url in re.findall(r'\]\(([^)]+)\)',s):
   if url!='artifact_checksums.sha256':assert (Q/url).is_file(),url
 for i in range(1,11):
  with Image.open(Q/'figures'/f'{i:02}.png') as im:
   assert im.size==(1430,741) or min(im.size)>=730
   im.verify()
 assert all(sha(Q/k)==v for k,v in j('deterministic_reproduction')['sha256'].items())
 assert len(j('acceptance_v2'))==9 and Counter(x['decision'] for x in j('acceptance_v2').values())=={'NO_GO':8,'CONDITIONAL_GO':1}
 assert not j('full_system_timing_validation_v2')['complete_batch_count']
 for k in ['baseline_resource_statistics_v2','baseline_timing_results_v2']:
  assert len(data(k))==6
  assert all(r['status']=='BLOCKED' and all(not v for key,v in r.items() if key.endswith('_ns') or key in ['throughput','utilization']) for r in data(k))
 assert all(sha(Q/'fast_mode_backend'/n)==v for n,v in j('fast_mode_readiness')['backend_sources'].items())
 assert all(sha(N/p.relative_to(Q/'source'))==sha(p) for p in (Q/'source').rglob('*') if p.is_file())
 assert j('source_protection')['status']=='PASS'
 assert sum(int(x['missing_gpu_calls']) for x in data('functional_batches_v2'))==24892
 assert sum(int(x['cold']) for x in data('functional_batches_v2'))==711123
 assert sum(int(x['calls']) for x in data('future_targeted_gpu_measurements'))==253016
 assert len(data('long_local_exp'))==2226 and j('maximum_protocol_test')['rows']==2903
 assert j('fast_mode_readiness')['default']=='DETAILED_MODE'
 print('Package data verification PASS')
if __name__=='__main__':verify()
