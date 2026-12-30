from common2 import *
import ast
for f in (o/'source').glob('*.py'):ast.parse(f.read_text())
for i in range(1,12):
    for ext in ('png','pdf','svg'):assert (o/'figures'/f'fig_{i:02}.{ext}').stat().st_size>1000
assert len(rows(o/'experiment_status.csv'))==41 and len(get('integration_readiness_updated.json')['status'])==16
for f in o.glob('*.csv'):
    with open(f) as stream:
        it=csv.reader(stream);h=next(it)
        assert len(set(h))==len(h) and all(len(x)==len(h) for x in it),f
for f in o.glob('*.md'):
    for dest in re.findall(r'\]\(([^)]+)\)',f.read_text()):assert (o/dest).exists(),dest
text=(o/'SYS-EXP-00B-2_report.md').read_text()
assert len(re.findall(r'^## \d+\.',text,re.M))==17
assert all((o/x['evidence']).exists() for x in rows(o/'experiment_status.csv'))
print('Verified report, 41 checks, CSV schemas, figure triplets, links, 16 readiness gates.')
