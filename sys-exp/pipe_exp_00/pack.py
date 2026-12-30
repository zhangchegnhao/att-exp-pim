from waves import *
import ast,re,subprocess
from PIL import Image
assert len(j('integration_readiness'))==9 and len(j('native_concurrency_validation')['cases'])==30
assert len(data('b0_b1_comparison'))==12 and len(data('overlap_windows'))==4608
assert j('repeat_check')['status']=='PASS' and len(j('repeat_check')['sha256'])==26
for k,h in j('repeat_check')['sha256'].items():assert sha(Q/k)==h
for f in list(PX.glob('*.md'))+[PX/'reproduce.sh']:
 shutil.copy2(f,Q/f.name)
(Q/'reproduce.sh').chmod(0o755)
for x in data('remaining_gaps'):assert (Q/x['evidence']).is_file(),x
for f in PX.glob('*.py'):ast.parse(f.read_text())
for f in PX.glob('*.sh'):subprocess.run(['bash','-n',str(f)],check=True)
for f in Q.glob('*.md'):
 for link in re.findall(r'\]\(([^)]+)\)',f.read_text()):
  assert (Q/link).is_file(),link
for i in range(1,11):
 with Image.open(Q/'figures'/f'{i:02}.png') as img:img.verify()
shutil.copytree(PX,Q/'source',dirs_exist_ok=True)
r=j('regression_results');r.update(second_B1_execution='PASS',deterministic_files=26,images_verified=10,links_checked=True)
save('regression_results.json',r)
fixed={}
for p in sorted(Q.iterdir()):
 if p.is_file() and p.name!='artifact_checksums.sha256' and p.suffix in ['.csv','.json','.gz','.yaml'] and p.name not in ['deterministic_outputs.json','regression_results.json']:
  fixed[p.name]=sha(p)
if len(sys.argv)>1:
 old=read(Path(sys.argv[1])/'deterministic_outputs.json')
 assert fixed==old,sorted(k for k in set(fixed)|set(old) if fixed.get(k)!=old.get(k))
save('deterministic_outputs.json',fixed)
with (Q/'artifact_checksums.sha256').open('w') as fp:
 for p in sorted(Q.rglob('*')):
  if p.is_file() and p!=Path(fp.name):print(sha(p),p.relative_to(Q),sep='  ',file=fp)
print('verified deterministic outputs',len(fixed),'packaged',len((Q/'artifact_checksums.sha256').read_text().splitlines()))
