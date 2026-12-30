"""Publish only after the pinned precheck inputs and tests have been verified."""
from io_utils import *
from resources import matrix
from importlib.metadata import version
import re,shutil,platform,subprocess,sys

def git_protection():
    before,after=O/'before',O/'after'
    assert (before/'files.sha256').read_bytes()==(after/'files.sha256').read_bytes()
    index={key[2:]:h for h,key in (row.split('  ',1) for row in (before/'files.sha256').read_text().splitlines())}
    first,last=[(x/'head').read_text().strip() for x in [before,after]]
    trans=(O/'git-transition.tsv').read_text().splitlines()
    for line in trans:
        action,key=line.split('\t')
        assert action=='A' and key.startswith('att_dram/') and index[key]==sha(key)
    assert not (before/'tracked.diff').stat().st_size and not (after/'tracked.diff').stat().st_size
    check=dict(head_before=first,head_after=last,tracked_additions_already_in_before=len(trans),
               sha256_index=sha(before/'files.sha256'),unchanged=len(index),
               excludes=['.git','.venv','__pycache__','sys-exp outside root','symlinks'])
    write('protection_check.json',check)
    return check

def verify():
    log=(O/'logs/att-audit.txt').read_text().strip()
    assert 'PASS 7803 protected 19 source 1448 outputs ready_for_review' in log
    counts={}
    for phase in ['initial','final']:
        for name,target in [('att_dram-tests',15),('att-extra',12),('tests',203)]:
            f=O/'logs'/f'{phase}-{name}.txt'
            text=f.read_text()
            assert text.rstrip().endswith('OK') and f'Ran {target} tests' in text
            counts[f.stem]=target
    reg=read(O/'adapter_regression_results.json')
    assert len(reg['att'])==6 and len(reg['exp'])==3
    assert all(r['before_cycles']==r['after_cycles'] and r['before_read_B']==r['after_read_B'] for r in reg['att']+reg['exp'])
    assert reg['lifecycle']['matched'] and len(rows(O/'exp_dram_candidate_comparison.csv'))==4
    assert len(rows(O/'router_trace_inventory.csv'))==6 and len(rows(O/'gpu_historical_checks.csv'))==5
    assert len(rows(O/'other_trace_protocols.csv'))==25
    assert len(rows(O/'memory_mapping.csv'))==192 and len(rows(O/'expert_placement.csv'))==16
    assert len(read(O/'routing_tests.json'))==6
    assert len(read(O/'event_engine_validation.json')['tests'])==19
    flows=read(O/'execution_flow_validation.json')
    assert len(flows)==6 and sum(x['event_count'] for x in flows)==58953
    write('regression_results.json',dict(tests=counts,local_adapters='PASS',mock_control_flow='PASS',audit=log,
                                        integrated_physical_tests='BLOCKED'))

def statuses():
    cases=[]
    def add(name,c,scope,run,stat,why,path):
        assert (O/path).is_file()
        cases.append(dict(experiment_id=name,configuration=str(c),workload_type=scope,execution_status=run,
                          validation_status=stat,failure_reason=why,output_path=path))
    for i,n in enumerate(['MHA32','GQA4','MQA1','P32 G8 preloaded','G8 queue x4','G4 pilot x32'],1):
        add(f'A{i:02}',n,'historical local','EXECUTED','PASS','','adapter_regression_results.json')
    for i,k in enumerate([32,8,4,1],1):
        add(f'C{i:02}',f'Hq32/Hkv{k}/L128','local numerical','EXECUTED','PASS','',f'raw/G{32//k}_128.json')
    for name,c in matrix():
        real=name.startswith('F')
        why='Capacity, hardware paths and GPU costs unresolved'
        if real:why+='; no matching B/input pair with prefill and 15 decode steps'
        add(name,c,'real candidate' if real else 'synthetic system','BLOCKED','NOT VALIDATED',why,
            'router_trace_inventory.csv' if real else 'capacity_report.csv')
        if not real:
            add(name+'-MOCK',c,'MOCK 1 MiB','EXECUTED','PASS','','execution_flow_validation.json')
            if name in ('B05','B06'):
                add(name+'-small',c,'MOCK 128 KiB','REJECTED','EXPECTED ERROR','CAPACITY_EXCEEDED layer 7',
                    'logs/diagnostics.txt' if (O/'logs/diagnostics.txt').exists() else 'logs/mock-128KiB.txt')
    for r in read(O/'routing_tests.json'):add(r['id'],r['routes'],'synthetic routing','EXECUTED','PASS','','routing_tests.json')
    for r in read(O/'event_engine_validation.json')['tests']:
        add(r['id'],r.get('expected',r['observed']),'unit','EXECUTED','PASS','','event_engine_validation.json')
    table('experiment_status.csv',cases)
    write('integration_readiness.json',dict(baseline='Hetero-PIM-Base-v1',frozen=False,
          att_freeze='NO_GO',exp_freeze='NO_GO',framework='GO',synthetic_functional='GO',
          decode_only_performance='NO_GO',prefill_decode='NO_GO',paper_performance='NO_GO',
          go_scope='local APIs, isolated backend regressions and Mock control flow only',blockers='missing_parameters.csv',
          next_stage_started=False))

def publish():
    check=git_protection()
    verify()
    statuses()
    for f in (S/'configs').glob('*.csv'):shutil.copyfile(f,O/f.name)
    for f in (S/'reports').glob('*.md'):shutil.copyfile(f,O/f.name)
    report=(O/'SYS-EXP-00_precheck_report.md')
    text=report.read_text()
    if check['head_before']==check['head_after']:
        note='本批 HEAD 保持在 '+check['head_after']+'。'
    else:
        note=f"本批 HEAD 从 {check['head_before']} 变为 {check['head_after']}。期间仓库外部提交把原本未跟踪的 {check['tracked_additions_already_in_before']} 份 ATT 文件纳入 Git，路径均在起始快照内。审计命令没有提交、撤销或切换版本。"
    text=text.replace('@@git@@',note).replace('@@count@@',str(check['unchanged']))
    report.write_text(text)
    files=[p for p in S.rglob('*') if p.is_file() and not {'experiments','__pycache__'}.intersection(p.relative_to(S).parts)]
    write('experiment_manifest.json',dict(scope='SYS-EXP-00 precheck only',command='bash sys-exp/reproduce.sh',
          host=platform.platform(),python=sys.version,packages={k:version(k) for k in ['numpy','matplotlib','PyYAML','pandas','torch','Pillow']},
          compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
          seeds=dict(ATT=606,expert_numeric=20261215,E3_profile=1042,pilot=42),
          output=str(O.resolve()),source_hashes={str(p.relative_to(S)):sha(p) for p in sorted(files)},
          protection=check,formal_results=False))
    for f in O.glob('*.md'):
        for rel in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            assert (O/rel).is_file(),rel
    (O/'artifact_checksums.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(O)}\n' for p in sorted(O.rglob('*'))
        if p.is_file() and p.name!='artifact_checksums.sha256'))
    print('PASS precheck artifacts',O)

if __name__=='__main__':publish()
