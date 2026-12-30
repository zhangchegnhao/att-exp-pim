from io_utils import *
from subprocess import run, STDOUT

def verify(root, hashes):
    different = [p for p,h in hashes.items() if not (root/p).is_file() or sha(root/p)!=h]
    return dict(count=len(hashes), different=different)

def audit():
    f=read(A/'freeze_status.json')
    manifest=read(A/'manifest.json')
    checks={'att_source':verify(Path(),manifest['source_sha256']),
            'att_outputs':verify(A,manifest['output_sha256']),
            'exp_source':verify(Path(),read(E/'source_versions.json')['source_hashes'])}
    reports=sorted(Path('att_dram/results').glob('*/*/*_report.md'))+sorted(Path('docs').glob('*.md'))+[E/'report.md']
    table('report_index.csv',[dict(path=str(p),sha256=sha(p),title=p.read_text().splitlines()[0]) for p in reports])
    sources=[A/'final_att_dram.yaml',A/'freeze_status.json',A/'manifest.json',E/'config_snapshot.yaml',
        E/'candidate_architectures.csv',E/'source_versions.json',P/'cases/multi_L32_G4.json',M,
        Path('configs/expert_die_v4_phase_b.yaml'),Path('third_party/attacc_simulator/src/devices.py')]
    with (O/'logs/gpu.txt').open('w') as log:
        try: gpu=run(['nvidia-smi','-L'],stdout=log,stderr=STDOUT).returncode
        except FileNotFoundError: gpu='missing'
    gates=['ATT physical_freeze=false, die=null','EXP V4 Phase B conditional configurations only, no hot/cold classifier',
           'UNKNOWN die-to-rank map, effective capacities, GPU operator coverage, TSV, external transfer and sync costs']
    write('hardware_freeze_manifest.json',dict(git=(O/'before/head').read_text().strip(),git_status=(O/'before/status').read_text(),
          full_snapshot='before/files.sha256',key_hashes={str(p):sha(p) for p in sources},checks=checks,
          att={k:f[k] for k in ('scope','approved','physical_freeze','status','outstanding','levels')},
          exp_candidates=[{k:r[k] for k in ('role','g','e','s','layout','loss','case')} for r in rows(E/'candidate_architectures.csv')],
          gpu_probe_exit=gpu,formal_gate='BLOCKED',reasons=gates))
    print(checks,flush=True)
    assert not checks['exp_source']['different']
    assert not checks['att_source']['different'] and not checks['att_outputs']['different']
    assert sha(sources[0])==f['config_sha256'] and not f['physical_freeze']
    assert config(sources[0])['capacity']['die'] is None
    assert len(rows(E/'candidate_architectures.csv'))==4
    print('Hardware admission BLOCKED. Only isolated diagnostics allowed.',flush=True)

if __name__=='__main__': audit()
