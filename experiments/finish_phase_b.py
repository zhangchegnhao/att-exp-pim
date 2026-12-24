from experiments.run_phase_b import *
from expert_die_sim.resource_monitor import windows,events
from expert_die_sim.metrics import group_metrics,throughput,depth
from experiments.run_ecg import batch,BASIC
from collections import defaultdict
import subprocess,tarfile,shutil

def baseline(D):
    out=D/'baseline'
    specs={n:json.loads((A/'cases'/f'{n}.json').read_text())['params'] for n in ('multi_P32_'+g for g in BASIC)}
    rows=batch(out,specs)
    for r in rows:
        name=r['case']+'.json'
        assert json.loads((A/'cases'/name).read_text())==json.loads((out/'cases'/name).read_text())
    save(out/'replay.csv',rows)
    print('PASS')

def collect(D):
    cases={k:json.loads((D/'cases'/(k+'.json')).read_text()) for k in plan()}
    tables=defaultdict(list)
    traces={}
    ids={}
    designs={}
    detail=[]
    for name,case in cases.items():
        s=case['summary']
        s['sections']=plan()[name]['sections']
        p=case['params']
        assert s['case']==name and p['lanes']==32 and p['fifo']==256
        seq,at=case['seq'],case['at']
        assert hashlib.sha256(json.dumps([seq,at]).encode()).hexdigest()==s['trace_hash']
        key=tuple(s[k] for k in ('w','mode','pct','seed','n','warm','k','shift'))
        assert ids.setdefault(key,s['trace_hash'])==s['trace_hash']
        traces[('test',*key)]=(seq,at)
        for split,seed,n in [('profile',1042,4096),('validation',2042,1024)]:
            key2=(split,s['w'],'routing',0,seed,n,0,s['k'],'stable')
            if key2 not in traces:traces[key2]=(routes(s['w'],n,s['k'],seed),None)
        assert group_metrics(case['tasks'],seq,at)==case['tokens']
        assert len(case['placement'])==16 and sum(x['useful_weight_bytes'] for x in case['placement'])==16*9437184
        assert all(t['response']==t['queue_wait']+t['service'] and t['target_ecg_id']==t['ecg_id'] for t in case['tasks'])
        assert s['expert_throughput']==throughput(case['tasks'],s['begin'],s['measurement_end'])
        assert s['logical_communication_bytes']==s['tasks']*(s['g']-1)*(1536 if s['layout']=='B' else 8192)
        assert 0<=s['mac_util']<=s['mac_busy']<=1
        assert s['bg_busy']<=4*s['makespan'] and s['inter_busy']<=s['makespan']
        if s['e']=='E5':
            cand=case['validation']
            assert min(cand,key=lambda c:(c['score'],c['beta']))['mapping']==s['mapping']
        s.update(expert_count_per_ecg=[q['expert_count'] for q in case['queues']],
                 predicted_load_per_ecg=[q['predicted_share'] for q in case['queues']],
                 measured_load_per_ecg=[q['measured_load'] for q in case['queues']],
                 mac_idle_cycles=16*s['makespan']-case['stats']['mac_busy_cycles'],
                 completed_window_tasks=sum(s['begin']<=r['end']<s['measurement_end'] for r in case['tasks']),
                 completed_window_groups=sum(s['begin']<=r['end']<s['measurement_end'] for r in case['tokens']))
        tables['resource_summary'].append(dict(**s,**{f'native_{k}':v for k,v in case['stats'].items()}))
        tables['resource_contention_summary'].append({k:s[k] for k in
            'case arbitration communication_queue_wait bg_wait inter_wait communication_backpressure dependency buffer_wait weight_wait mean_queue_wait'.split()})
        for section in s['sections']:
            target=dict(granularity='ecg_granularity_results',placement='placement_comparison',intensity='load_intensity_results',
                        layout='layout_contention_results',shift='distribution_shift_results').get(section,section+'_results')
            tables[target].append(s)
        for src,dest in [('tasks','expert_task_metrics'),('tokens','token_group_metrics'),('queues','ecg_queue_metrics'),
                         ('placement','expert_placement_table'),('validation','validation_scores')]:
            tables[dest].extend(dict(case=name,**x) for x in case[src])
        tables['expert_residency'].extend(dict(case=name,physical_bank=b,allocated_weight_bytes=sum(x['allocated_weight_bytes']//s['g'] for x in case['placement'] if b in x['physical_bank_ids']),
              available=capacity(p,s['g'])['available_per_bank']) for b in range(16))
        path=D/'traces'/name
        if path.exists():
            with np.load(D/'cases'/(name+'.npz')) as data:
                ww=list(windows(case,data,CONFIG['window']))
                tables['resource_occupancy_windows'].extend(dict(case=name,**row) for row in ww)
                save(path/'resource_occupancy_windows.csv',ww)
            save(path/'resource_wait_trace.csv',events(case,path))
            detail.append(name)
    for ss in tables['layout_contention_results']:
        pair=[r for r in tables['layout_contention_results'] if all(r[k]==ss[k] for k in ('trace_hash','g','s','intra','inter','mapping'))]
        assert len(pair)==2 and set(r['layout'] for r in pair)=={'A','B'}
    tables['placement_ablation']=tables['placement_comparison']+tables['K_results']
    (D/'workloads').mkdir(exist_ok=True)
    for key,(seq,at) in traces.items():
        name='_'.join(map(str,key))
        file=D/'workloads'/(name+'.json')
        dump(file,[seq,at])
        f,c=statistics(seq)
        meta=dict(trace=name,split=key[0],w=key[1],mode=key[2],pct=key[3],seed=key[4],n=key[5],warm=key[6],k=key[7],shift=key[8],
                  trace_hash=hashlib.sha256(json.dumps([seq,at]).encode()).hexdigest())
        tables['workload_summary'].append(dict(**meta,cv=float(f.std()/f.mean()),max_pair=int(c.max()),pairs=int(c.sum()//2)))
        for i,v in enumerate(f):
            tables['expert_access_frequency'].append(dict(**meta,expert=i,count=int(v),share=v/f.sum(),inclusion=v/len(seq)))
            tables['coactivation_matrix'].append(dict(**meta,expert=i,**{f'e{j}':int(x) for j,x in enumerate(c[i])}))
    dump(D/'coactivation_summary.json',tables['workload_summary'])
    for key,rows in tables.items():save(D/(key+'.csv'),rows)
    print('PASS',len(cases),len(traces),detail)

def archive(D):
    hashes=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    paths=[f for d in ['expert_sim','expert_die_sim','experiments','configs','ramulator_bridge','tests','scripts','functional']
           for f in Path(d).rglob('*') if f.is_file() and '__pycache__' not in f.parts]
    old=json.loads((A/'source_versions.json').read_text())['source_hashes']
    changed=[f for f in old if hashes(f)!=old[f]]
    assert set(changed)<=set(['expert_sim/computing_group.py','expert_sim/memory/local_streaming_backend.py',
                              'ramulator_bridge/ecg.cpp','ramulator_bridge/ecg_stream.h']),changed
    paths+=list((A/'cases').glob('multi_*.json'))+[Path('third_party/attacc_simulator/ramulator2/attacc_bank.yaml'),
            Path('results/expert_v3/20261215T131726963811362Z/balanced.yaml'),A/'source_versions.json',Path(CONFIG['phase_v31'])/'summary.json']
    with tarfile.open(D/'source.tar.gz','w:gz') as tar:
        for f in paths:tar.add(f)
    files=changed+[str(f) for f in paths if 'phase_b' in str(f) or 'expert_die_sim' in str(f) or f.name in ('libdie.so','build_die.sh')]
    (D/'files_changed.txt').write_text('\n'.join(sorted(set(files+['docs/expert_die_phase_b.md'])))+'\n')
    dump(D/'source_versions.json',dict(source_hashes={str(f):hashes(f) for f in paths},baseline_changed=changed,
        python=sys.version,command='bash scripts/run_expert_die_phase_b.sh',ramulator=json.loads((A/'source_versions.json').read_text())['ramulator']))
    shutil.copy('configs/expert_die_v4_phase_b.yaml',D/'config_snapshot.yaml')
    print('PASS source integrity',len(paths),changed)
if __name__=='__main__':globals()[sys.argv[1]](Path(sys.argv[2]))
