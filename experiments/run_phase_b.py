from pathlib import Path
import sys, json, time, resource, hashlib, yaml
from dataclasses import asdict
from itertools import product
import numpy as np
from experiments.run_ecg import make_config, check_links, bridge, save, dump, World
from expert_sim.computing_group import capacity
from expert_die_sim.workload import routes, statistics, tasks, arrivals
from expert_die_sim.placement import topology, Residency, assign, objective
from expert_die_sim.task_manager import Die

CONFIG=yaml.safe_load(Path('configs/expert_die_v4_phase_b.yaml').read_text())
A=Path(CONFIG['phase_a'])

def params(g,supply,count,layout='B',intra=16,inter=16,loss=0,preloaded=False):
    p=json.loads((A/'cases'/f'multi_{supply}_G{g}.json').read_text())['params']
    return dict(p,layout=layout,tasks=count,intra=intra,inter=inter,loss=loss,preloaded=preloaded)

def simulate(p,table,jobs,path=None):
    t=time.perf_counter()
    if path:path.mkdir(parents=True,exist_ok=True)
    w=Die(p,make_config(p,len(table.groups[0])),table,jobs,CONFIG['window'],path)
    k=w.drive()
    check_links(w.fabric.trace)
    assert not any(w.waiting)
    assert sorted(r['task'] for r in w.records)==list(range(len(jobs)))
    for j in range(len(table.groups)):
        rs=[r for r in w.records if r['ecg_id']==j]
        assert [r['task'] for r in rs]==[x['task_id'] for x in w.jobs if x['target_ecg_id']==j]
        assert all(a['end']<=b['start'] for a,b in zip(rs,rs[1:]))
    k.update(heap_peak=w.q.high,wall_s=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return w,k

def pilot(D):
    for name,seq,g in [('repeat',[[e] for e in [0,2,0,5,2]],8),('pilot',routes('W2',16,2,42,8),4)]:
        path=D/name
        jobs=tasks(seq,arrivals('A1',len(seq),100000,42))
        p=params(g,'P32',len(jobs))
        table=Residency(p,topology(8,g),[((0,i),i//g) for i in range(8)])
        w,k=simulate(p,table,jobs,path)
        assert k['refresh_count'] and k['macs']==len(jobs)*4718592
        assert k['physical_weight_payload_bytes']==len(jobs)*9437184
        dump(path/'validation.json',dict(stats=k,params=p,table=list(table.rows.values()),status='PASS'))
        save(path/'expert_task_metrics.csv',w.records)
        print(name,k,flush=True)
    print('PASS')


def validate(D):
    import ctypes as C
    assert 'PASS' in (D/'pilot.log').read_text()
    lib,d=bridge()
    rows=[]
    for loss,g,l in product(CONFIG['loss'],[1,2,4,8],'AB'):
        p=params(g,'L32',1,l,loss=loss)
        cap=capacity(p,g)
        q=16//g
        limit=cap['experts_per_ecg']
        table=Residency(p,topology(16,g),[((0,i),i%q) for i in range(q*limit)])
        gu=table.rows[0,0]['up_weight_addresses'][0]
        ranges=[]
        for r in table.rows.values():
            for b,a,u,v in zip(r['physical_bank_ids'],r['gate_weight_addresses'],r['up_weight_addresses'],r['down_weight_addresses']):
                end=a+cap['shard_bytes']
                assert a<u<v<end<=(b<<24)+cap['available_per_bank'] and u-a==v-u==gu
                ranges.extend([(a,u),(u,v),(v,end)])
        ranges.sort()
        assert all(b<=c for (_,b),(c,_) in zip(ranges,ranges[1:]))
        aa=np.array([x for a,b in ranges for x in (a,b-32)],np.int64)
        decoded=np.empty((len(aa),7),np.int32)
        lib.decode_many(d,len(aa),C.c_void_p(aa.ctypes.data),C.c_void_p(decoded.ctypes.data))
        assert not decoded[:,:3].any() and np.all(decoded[:,3]*4+decoded[:,4]==aa>>24)
        assert np.all(decoded[:,5]==(aa>>10&16383))
        rows.append(dict(**cap,layout=l,max_resident=len(table.rows),verified_ranges=len(ranges),
                         allocated_per_bank=table.used,fixed16='PASS' if q*limit>=16 else 'CAPACITY_INFEASIBLE'))
    assert [r['max_resident'] for r in rows if r['layout']=='B' and not r['loss_percent']]==[16,24,28,28]
    save(D/'capacity_results.csv',rows)
    freq=[]
    for w in ['C0','C1','C2']:
        f,c=statistics(routes(w,4096,2,42))
        assert len(set(f))==1
        freq.append(int(c.max()))
    assert freq[0]<freq[1]<freq[2]
    # 32 tokens of two experts, each ECG continuously backlogged, no input preload.
    seq=routes('C0',32,2,700)
    jobs=tasks(seq,[0]*len(seq))
    p=params(4,'L32',len(jobs))
    table=Residency(p,topology(16,4),[((0,i),i//4) for i in range(16)])
    w,k=simulate(p,table,jobs)
    save(D/'saturation_tasks.csv',w.records)
    ends=sorted(r['end'] for r in w.records)
    ref=48e9/(ends[55]-ends[7])
    assert all(sum(r['ecg_id']==j for r in w.records)==16 for j in range(4))
    dump(D/'saturation.json',dict(params=p,seed=700,seq=seq,stats=k,reference=ref,finite=64e9/ends[-1],
                                  peak_coactivation=freq,status='PASS'))
    print('PASS',ref,k['wall_s'])

from multiprocessing import Pool
from functools import lru_cache
from collections import Counter
import csv,os,gc
from expert_die_sim.metrics import summarize

@lru_cache(None)
def fit(w,k,g,strategy,seed,limit):
    # Independent profiling and validation. Same validation loss across all beta values.
    f,c=statistics(routes(w,CONFIG['profile_tokens'],k,1042))
    vf,vc=statistics(routes(w,CONFIG['validation_tokens'],k,2042))
    t=time.perf_counter()
    candidates=[]
    for beta in CONFIG['beta'] if strategy=='E5' else [0]:
        m=assign(strategy,16//g,limit,f,c,beta,seed)
        l,r=objective(m,vf,vc,16//g)
        candidates.append(dict(beta=beta,mapping=m,val_load=l,val_pairs=r,score=l+r))
    best=min(candidates,key=lambda x:(x['score'],x['beta']))
    return best,candidates,f,(time.perf_counter()-t)*1000

def plan():
    specs={}
    def add(section,w='W2',g=4,s='L32',e='E0',seed=42,mode='A1',pct=75,k=2,
            warm=8,n=16,rseed=101,layout='B',intra=16,inter=16,stripe=False,shift='stable',loss=0,pre=False):
        d=dict(w=w,g=g,s=s,e=e,seed=seed,mode=mode,pct=pct,k=k,warm=warm,n=n,rseed=rseed,
               layout=layout,intra=intra,inter=inter,stripe=stripe,shift=shift,loss=loss,pre=pre)
        name='_'.join(map(str,d.values()))
        specs.setdefault(name,dict(**d,sections=[]))['sections'].append(section)
    for w,g,s in product(['W0','W1','W2','C2'],[1,2,4,8],['L32','P32']):
        add('granularity',w,g,s)
    for g in (1,2,4,8):
        for pct in CONFIG['loads']:
            add('intensity','W0',g,pct=pct)
        for mode in ('A2','A3'):
            add('bursts','W2',g,mode=mode,s='P32')
        add('saturation','C0',g,mode='A0',warm=0,n=24)
    for w in ('W2','C0','C1','C2'):
        for g in ([2,4,8] if w=='W2' else [4]):
            for e in ('E0','E1','E2','E3','E4','E5'):
                for rs in (CONFIG['random_placements'] if e=='E2' else [101]):
                    add('placement',w,g,e=e,rseed=rs)
    for w,shift in [('W2','frequency'),('C2','coactivation')]:
        for e in ('E0','E3','E4','E5'):
            add('shift',w,e=e,shift=shift)
            add('shift',w,e=e)
        for seed in CONFIG['seeds']:
            for e in ('E0','E3','E5'):
                add('replication',w,e=e,seed=seed,n=40)
    for k in (1,4,8):
        for e in ('E3','E5'):
            add('K','C2',k=k,warm=0,n=16 if k==1 else 8,e=e)
    for g,s in product([2,4,8],['L32','P32']):
        for l in 'AB':
            add('layout','W2',g,s,layout=l)
    for w,mode,b1,b2 in [('W0','A1',16,16),('C2','A1',16,16),('W2','A3',16,16),
                         ('C2','A3',4,4),('C2','A3',8,8),('C2','A3',32,32),('C2','A3',16,16),
                         ('C2','A3',4,16),('C2','A3',16,4)]:
        for l in 'AB':
            add('layout',w,4,'P32',mode=mode,layout=l,intra=b1,inter=b2)
    for s in ('RD','L128','P32','L32'):
        for stripe in (False,True):
            add('robustness','W2',4,s,'E3',stripe=stripe,n=8,warm=4)
    for loss in CONFIG['loss']:
        add('loss',e='E3',loss=loss)
    add('preload',pre=True)
    for w in ('C0','C1','C2'):
        for seed in CONFIG['seeds']:
            for e in ('E3','E5'):
                add('matched',w,e=e,seed=seed,n=40)
    return specs

def run_case(arg):
    D,name,d,ref=arg
    path=D/'cases'/(name+'.json')
    g,k,w=d['g'],d['k'],d['w']
    period=k*1e11/(ref*d['pct'])
    length=d['warm']+d['n']
    at=arrivals(d['mode'],length,period,d['seed'])
    seq=routes(w,length,k,d['seed'],shift=d['shift'])
    jobs=tasks(seq,at)
    signature=hashlib.sha256(json.dumps([seq,at]).encode()).hexdigest()
    p=params(g,d['s'],len(jobs),d['layout'],d['intra'],d['inter'],d['loss'],d['pre'])
    limit=capacity(p,g)['experts_per_ecg']
    best,candidates,f,ms=fit(w,k,g,d['e'],d['rseed'],limit)
    m=best['mapping']
    table=Residency(p,topology(16,g,d['stripe']),[((0,i),j) for i,j in enumerate(m)])
    trace=d['mode']=='A3' and g==4 and d['s']=='P32' and d['intra']==d['inter']==16 and w=='W2'
    detail=D/'traces'/name if trace else None
    world,stats=simulate(p,table,jobs,detail)
    r,tokens,queues=summarize(world,stats,d,at,seq,m,f)
    r.update(case=name,trace_hash=signature,selected_beta=best['beta'],deploy_ms=ms,mapping=m,**d)
    if trace:
        save(detail/'communication_trace.csv',world.fabric.trace)
        save(detail/'task_arrival_trace.csv',world.jobs)
        save(detail/'task_dispatch_trace.csv',world.dispatch_trace)
        save(detail/'task_completion_trace.csv',world.records)
        dump(detail/'events.json',world.samples)
    np.savez_compressed(D/'cases'/(name+'.npz'),bins=world.channel.windows,
        aux=np.array([[i,b,('SiLU','MUL','Reducer','Z_port').index(op),v] for (i,b,op),v in world.aux.items()]),
        links=np.array([[4 if x['link']=='X' else x['link'],x['task'],x['ready'],x['start'],x['end']] for x in world.fabric.trace]))
    dump(path,dict(params=p,config=asdict(world.cfg),stats=stats,seq=seq,at=at,placement=list(table.rows.values()),
        validation=candidates,summary=r,tasks=world.records,tokens=tokens,queues=queues))
    print(name,round(r['finite_rate']),round(r['mean_token_group_latency']),round(stats['wall_s'],2),flush=True)
    del world
    gc.collect()
    return name

def sweep(D):
    ref=json.loads((D/'saturation.json').read_text())['reference']
    assert 'PASS' in (D/'pilot.log').read_text() and (D/'capacity_results.csv').exists()
    specs=plan()
    dump(D/'plan.json',specs)
    (D/'cases').mkdir(exist_ok=True)
    todo=[(D,name,d,ref) for name,d in specs.items() if not (D/'cases'/(name+'.json')).exists()]
    print('cases',len(todo),flush=True)
    with Pool(int(os.getenv('WORKERS','10')),maxtasksperchild=3) as pool:
        for name in pool.imap_unordered(run_case,todo,chunksize=1):pass
    print('PASS',len(specs))
if __name__=='__main__':globals()[sys.argv[1]](Path(sys.argv[2]))
