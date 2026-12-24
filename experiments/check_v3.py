from .v3_common import *
import hashlib,subprocess,sys,re,tarfile
from collections import Counter
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cmd(*a):return subprocess.check_output(a,text=True).strip()
def snapshot(D):
    version={}
    for path in [R,R.parent,R.parent.parent/'LLMSimulator']:
        version[path.name]=dict(commit=cmd('git','-C',path,'rev-parse','HEAD'),status=cmd('git','-C',path,'status','--short'))
    local=[p for folder in ('expert_sim','tests','experiments','configs','scripts','ramulator_bridge','functional') for p in Path(folder).rglob('*') if p.suffix in ('.sh','.py','.yaml','.cpp','.h')]
    source=local+[R/'libramulator.so',R/'ramulator2',R/'attacc_bank.yaml',R/'trace_gen/attacc_bank.trace',R/'trace_gen/gen_trace_attacc_bank.py',*V.glob('*.yaml'),*sorted(x for x in (R/'src').rglob('*') if x.is_file())]
    version.update(sha256={str(p):sha(p) for p in source},compiler=cmd('g++','--version').splitlines()[0],python=sys.version,numpy=np.__version__)
    dump(D/'source_versions.json',version)
    (D/'config_snapshot.yaml').write_text(yaml.safe_dump({str(p):yaml.safe_load(p.read_text()) for p in [*Path('configs').glob('*.yaml'),V/'balanced.yaml',V/'storage.yaml',V/'performance.yaml',R/'attacc_bank.yaml']}))
    base=Path('archives/expert_v2_v3base.tar.gz')
    with tarfile.open(base) as f:
        before={x.name:f.extractfile(x).read() for x in f if x.isfile()}
    changes=[('MODIFIED ' if str(p) in before else 'ADDED ')+str(p) for p in sorted(local) if before.get(str(p))!=p.read_bytes()]
    (D/'files_changed.txt').write_text('\n'.join(changes+['ADDED docs/attacc_dram_analysis.md','ADDED docs/expert_pu_v3.md','GENERATED ramulator_bridge/libexpert.so',f'GENERATED {D}/'])+'\n')
    with tarfile.open(D/'source.tar.gz','w:gz') as f:
        for p in local:f.add(p)
def check(D):
    logs=['regression','fixed','integration','unittest']
    counts={}
    for name in logs:
        txt=(D/(name+'.log')).read_text()
        assert txt.strip().endswith('OK')
        counts[name]=int(re.search(r'Ran (\d+) tests',txt)[1])
    assert counts['regression']==61 and counts['unittest']==counts['integration']+61
    src=json.loads((D/'source_versions.json').read_text())
    assert all(sha(Path(p))==v for p,v in src['sha256'].items())
    src['libexpert_sha256']=sha(Path('ramulator_bridge/libexpert.so'))
    dump(D/'source_versions.json',src)
    def load(file):
        with (D/(file+'.csv')).open() as f:return list(csv.DictReader(f))
    rows=load('dram_expert_results')
    assert len(set(v['case'] for v in rows))==len(rows)
    for v in rows:
        if v['backend']=='ramulator':
            assert v['issued']==v['accepted']==v['returned']=='294912'
            assert v['useful_mac_operations']=='4718592' and v['final_output_collection_bytes']=='8192'
            assert int(v['allocated_peak_bytes'])<=int(v['weight_fifo_capacity_bytes'])
            assert int(v['outstanding_request_peak'])<=int(v['outstanding'])
            assert int(v['refresh_count'])%2==0
            assert int(v['mac_busy_cycles'])+int(v['weight_supply_stall_cycles'])+int(v['input_supply_stall_cycles'])+int(v['barrier'])+int(v['buffer_stall_cycles'])+int(v['dependency_stall_cycles'])==sum(map(int,v['per_bank_completion_time'].split(','))),v['case']
        assert sum(int(v[k]) for k in 'private_input_storage_bytes shared_input_storage_bytes local_chunk_storage_bytes activation_storage_bytes z_storage_bytes output_storage_bytes weight_fifo_storage_bytes reduction_buffer_bytes communication_fifo_bytes explicit_register_bytes'.split())==int(v['total_storage_bytes'])
    assert len(list((D/'figures').glob('*.png')))==12
    assert all(len(list((D/'traces'/case).glob('*.csv')))==8 for case in ['default','B4_B','B5_B','B6_B','F1_O1_L8'])
    assert all(v['status']=='PASS' for v in load('trace_calibration'))
    assert all(v['status']=='PASS' for v in json.loads((D/'address_validation.json').read_text()).values())
    selection=json.loads((D/'selection.json').read_text())
    for k,n in selection.items():
        assert (D/(k+'.yaml')).read_bytes()==(D/'cases'/(n+'.yaml')).read_bytes()
    print('PASS source hashes, calibration, tests, layouts, queue bounds, end-to-end accounting, storage sums, candidates, traces, plots')
    summary=dict(run_id=D.name,tests=counts,stages={f'Phase {i}':'PASS' for i in range(7)},sweep_records=len(rows),by_backend=dict(Counter(v['backend'] for v in rows)),pareto=len(load('pareto_candidates')),selection=selection,
        rejected=json.loads((D/'invalid.json').read_text()),native_expert='NOT IMPLEMENTED',native_mac_completion='UNKNOWN',model='Mode B local RD timing proxy, 1 GHz PU assumption',command='bash scripts/run_expert_v3.sh',
        comparison=[{k:v[k] for k in 'case backend total_cycles effective_weight_rate lanes mac_arithmetic_utilization total_buffer_bytes total_storage_bytes'.split()} for v in load('v1_v2_v3_comparison')])
    dump(D/'summary.json',summary)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    (snapshot if sys.argv[1]=='snapshot' else check)(Path(sys.argv[2]))
