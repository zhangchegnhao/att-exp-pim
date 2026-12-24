"""Selection, source freezing and invariants for the V3.1/V4 study."""
from .run_ecg import *
import subprocess,tarfile,hashlib,shutil
def read(d,f):
    with (d/(f+'.csv')).open() as h:return list(csv.DictReader(h))
def snapshot(D,E):
    files=[p for root in ('configs','scripts','expert_sim','experiments','ramulator_bridge','tests','functional') for p in Path(root).rglob('*') if p.suffix in ['.py','.yaml','.cpp','.h','.sh']]
    files+=list(V3.parent.glob('*.yaml'))+[R/'attacc_bank.yaml',R/'libramulator.so',R/'ramulator2',Path('ramulator_bridge/libecg.so'),Path('ramulator_bridge/libexpert.so')]
    files+=sorted(p for p in (R/'src').rglob('*') if p.is_file())
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    def cmd(*args):return subprocess.check_output(args,text=True).strip()
    meta=dict(source_hashes={str(p):sha(p) for p in files},ramulator=cmd('git','-C',R,'rev-parse','HEAD'),attacc=cmd('git','-C',R.parent,'rev-parse','HEAD'),python=sys.version,compiler=cmd('g++','--version').splitlines()[0],commands=['bash scripts/run_expert_v31.sh','bash scripts/run_expert_ecg.sh <V31_RESULT_DIR>'],baseline=str(V3.parent))
    ref=json.loads((V3.parent/'source_versions.json').read_text())
    changed=[k for k,v in ref['sha256'].items() if sha(Path(k))!=v]
    assert set(changed)<=set(['expert_sim/config.py'])
    with tarfile.open(V3.parent/'source.tar.gz') as tf:before={x.name for x in tf if x.isfile()}
    project=[p for p in files if not p.is_absolute() and p.suffix!='.so']
    changes=['MODIFIED '+k for k in changed]+['ADDED '+str(p) for p in sorted(project) if str(p) not in before]+['ADDED docs/expert_internal_bandwidth.md','ADDED docs/expert_ecg_granularity.md','GENERATED ramulator_bridge/libecg.so',str(D),str(E)]
    for d in (D,E):
        d.mkdir(parents=True,exist_ok=True)
        (d/'files_changed.txt').write_text('\n'.join(changes)+'\n')
        dump(d/'source_versions.json',meta)
        (d/'config_snapshot.yaml').write_text(yaml.safe_dump(dict(v31=PARAM,ecg=TOPO,baseline=yaml.safe_load(V3.read_text()),profiles=MODELS)))
        with tarfile.open(d/'source.tar.gz','w:gz') as f:
            for p in project:f.add(p)
def choose(D,E):
    one={r['case']:r for r in read(E,'resource_summary')}
    multi={r['case']:r for r in read(E,'ecg_concurrency_results')}
    selected=[];front=[];full=[]
    def vector(row):
        return (row['latency_ns'],row['makespan'],-row['residents_8banks'],row['single_storage_B'],row['assigned_lanes'])
    for key in MODELS:
        domain=[]
        for pl in BASIC:
            a=one[key+'_'+pl];b=multi['multi_'+key+'_'+pl]
            n=int(a['banks_per_expert'])
            assert int(b['total_resource_budget'])==53040 and int(b['physical_mac_lanes'])==256
            domain.append(dict(profile=key,placement=pl,latency_ns=int(a['elapsed_time_ns']),makespan=int(b['makespan']),throughput=float(b['expert_throughput']),
                    residents_8banks=capacity(settings(),n)['experts_per_8banks'],single_storage_B=int(a['total_resource_budget']),assigned_lanes=int(a['total_assigned_mac_lanes'])))
        for r in domain:
            v=vector(r)
            r['pareto']=not any(vector(x)!=v and all(i<=j for i,j in zip(vector(x),v)) for x in domain)
            if r['pareto']:front.append(r)
        full.extend(domain)
        for role,winner in [('latency',min((r for r in one.values() if r['case'].startswith(key+'_')),key=lambda v:int(v['elapsed_time_ns']))['placement']),
                ('throughput',min(domain,key=lambda r:r['makespan'])['placement']),
                ('capacity',min(domain,key=lambda r:(-r['residents_8banks'],r['makespan']))['placement'])]:
            name=('multi_' if role!='latency' else '')+key+'_'+winner
            selected.append(dict(profile=key,objective=role,placement=winner,case=name,params=json.loads((E/'cases'/(name+'.json')).read_text())['params']))
    save(E/'pareto_candidates.csv',front);save(E/'joint_designs.csv',full)
    (E/'candidates.yaml').write_text(yaml.safe_dump(selected))
    choices=[]
    raw=read(D,'bandwidth_lane_matching')
    for x in read(D,'mac_lane_selection'):
        if x['family'] not in ['M0','M1','M2']:continue
        v=next(r for r in raw if r['case'].split('_')[0]==x['family'] and r['rate']==x['rate'] and r['active']==x['active'] and r['lanes']==x['L99'])
        choices.append(dict(case=v['case'],cycles=int(v['total_cycles']),params={k:yaml.safe_load(v[k]) for k in PARAM['default']}))
    (D/'pu_candidates.yaml').write_text(yaml.safe_dump(choices))
    for f in ('weight_supply_comparison','local_streaming_microbenchmarks','mac_lane_selection','input_robustness'):
        assert len(read(D,f))>0
    for r in read(D,'weight_supply_comparison')+list(one.values())+list(multi.values()):
        assert r['accepted']==r['issued']==r['returned']
        assert int(r['allocated_peak_bytes'])<=int(r['fifo'])
        assert int(r['physical_weight_payload_bytes'])==int(r['tasks'])*9437184
        assert int(r['macs'])==int(r['tasks'])*4718592
        if r['model']!='M0':assert int(r['weight_interface_busy_cycles'])==0
    for r in multi.values():
        assert int(r['initial_input_bytes'])==32768 and int(r['output_bytes'])==65536
    for name in ('B8','B16'):
        assert any(r['case']==name and int(r['total_cycles'])=={'B8':1009009,'B16':1008596}[name] for r in raw+read(D,'weight_supply_comparison'))
    print('PASS source check, physical bytes, issued/returned, FIFO, equal work and budgets')
    dump(E/'summary.json',dict(status='PASS',functional=len(read(E,'ecg_functional_validation')),single=len(one),capacity=len(read(E,'ecg_capacity_results')),concurrent=len(multi),matched_loss50=len(read(E,'capacity_matched_four_tasks')),frontier=len(front),candidates=selected))
    snapshot(D,E)
def regress(D,E):
    for name,t in [('balanced',1009009),('performance',1008596),('storage',1550078)]:
        from .run_dram_expert import execute
        r=execute((D,name,yaml.safe_load((V3.parent/(name+'.yaml')).read_text()),False))
        assert r['total_cycles']==t
        if name!='storage':assert r['total_storage_bytes']==11480
if __name__=='__main__':globals()[sys.argv[1]](Path(sys.argv[2]),Path(sys.argv[3]))
