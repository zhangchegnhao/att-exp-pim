from base3 import *
import ast,platform
def verify():
    for f in (h/'source').rglob('*.py'):ast.parse(f.read_text())
    for f in h.glob('*.csv'):
        with f.open() as stream:
            reader=csv.reader(stream);header=next(reader)
            assert len(header)==len(set(header)) and all(len(r)==len(header) for r in reader),f
    for f in h.glob('*.md'):
        for path in re.findall(r'\]\(([^)]+)\)',f.read_text()):assert (h/path).exists(),path
    for f in h.glob('*.json'):read(f)
    assert len(re.findall(r'^## \d+\.',(h/'SYS-EXP-00B-3_report.md').read_text(),re.M))==19
    assert len(get('integration_readiness_updated.json')['status'])==15
    assert get('experiment_counts.json')['overall']==dict(PASS=21,BLOCKED=11,NOT_VALIDATED=3)
    for x in rows(h/'experiment_status.csv'):assert (h/x['evidence']).is_file()
    for i in range(1,15):
        for ext in ['pdf','png','svg']:assert (h/'figures'/f'fig_{i:02}.{ext}').stat().st_size>1024
    for f in (c/'outputs.txt').read_text().splitlines():assert (h/f).exists(),f
    print('Verified schemas, links, 19 sections, 15 gates, 35 tests, 42 figure files.')
save('experiment_manifest.json',dict(stage='SYS-EXP-00B-3',run=h.name,head=get('protection_check.json')['head'],source_sha256=sha(h/'source.sha256'),inputs='calibration_evidence_register.json',python=platform.python_version(),hardware='target_system_assumptions.yaml',measurements=0,lookup_rows=0,counts=get('experiment_counts.json'),synthetic_seed=914,physical_calibration=False,formal_performance=False,execution='bash reproduce.sh',frozen=False))
verify()
