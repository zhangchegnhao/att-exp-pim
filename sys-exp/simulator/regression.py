from dataclasses import fields,asdict
from io_utils import *
from adapters import Attention,Expert,ATTAdapter,EXPAdapter
from att_dram.integrated.validation import Numeric
from experiments.run_phase_b import params,simulate,tasks,Residency,topology,routes,arrivals
from functional.expert_validation import run
import torch

def stable(x):
    return json.loads(json.dumps(x,default=lambda v:v.item(),allow_nan=False))

def compare(a,b):
    left,right=stable(a),stable(b)
    if left!=right:
        keys=[k for k in set(left)|set(right) if left.get(k)!=right.get(k)]
        raise AssertionError(keys)

def att_cmd(k,n):
    return Attention(0,0,0,'MHA' if k==32 else 'MQA' if k==1 else 'GQA',32,k,128,n,'Q','KV',('logical:ATT',),'O')

def resident():
    torch.manual_seed(config(A/'config_snapshot.yaml')['seed'])
    torch.set_num_threads(1)
    pages=[]
    results=[]
    archive=rows(A/'raw/selected_numeric.csv')
    for k in config(A/'config_snapshot.yaml')['shapes']:
        cmd=att_cmd(k,128)
        a=ATTAdapter(cmd)
        plan=a.allocate()
        test=Numeric(a.device.w)
        out,raw=a.execute(test)
        a.release(final=True)
        name=f'G{32//k}_128'
        gold=read(A/f'workloads/api_{name}.json')
        write(f'raw/{name}.json',dict(command=asdict(cmd),result=out,backend=raw,numerical=test.rows))
        for data in (gold,raw):data.pop('placement_ns')
        compare(gold,raw)
        num=next(v for v in archive if int(v['hkv'])==k)
        assert test.rows[0]['passed'] and float(num['max_abs'])==test.rows[0]['max_abs']
        used=set()
        for r,j,t,b,x in plan.extents:
            assert (b,x) not in used and x%16384==0 and x+16384<=raw['requirements']['physical_capacity_B']//16
            used.add((b,x))
            pages.append(dict(space=name,request=r,head=j,block=t,bank=b,start_in_bank_B=x,end_in_bank_B=x+16384))
        z=raw['metrics']
        assert z['heads']==32 and z['output_physical']==32*128*4 and len(used)==k*4
        results.append(dict(k=k,mode=cmd.attention_type,source=str(A/f'workloads/api_{name}.json'),
            before_cycles=gold['metrics']['cycles'],after_cycles=z['cycles'],before_read_B=gold['metrics']['read_bytes'],
            after_read_B=z['read_bytes'],allocated_B=z['allocated_B'],metadata_B=z['meta_B'],max_abs=test.rows[0]['max_abs'],
            output_elements=test.rows[0]['elements'],equal=True))
    table('kv_cache_mapping.csv',pages)
    return results

def lifecycle():
    a=ATTAdapter(att_cmd(4,128))
    old=a.allocate()
    for i in range(16):
        visible=a.append()
        assert set(old.extents)<=set(a.plan.extents)
        out,raw=a.execute()
        assert visible==raw['metrics']['visible'] and out['context_length']==129+i
        a.release(final=i==15)
        old=a.device.plan
    final=a.device.ExportPerformanceResult()
    expected=read(A/'workloads/selected_B_128.json')
    write('raw/lifecycle.json',dict(steps=a.device.steps,result=final))
    for x,y in zip(a.device.steps,expected['steps'],strict=True):
        compare({k:v for k,v in x.items() if k!='control_ns'},{k:v for k,v in y.items() if k!='control_ns'})
    assert final['elapsed_lifecycle']==expected['result']['elapsed_lifecycle'] and a.plan is None
    return dict(steps=len(a.device.steps),cycles=a.device.now,drain=final['drain'],commands=final['cumulative_commands'],matched=True)

def exp_case(name,seq,when,g):
    jobs=tasks(seq,when)
    p=params(g,'P32',len(jobs),preloaded=name=='A04')
    t=Residency(p,topology(8,g),[((0,i),i//g) for i in range(8)])
    commands=[]
    for e in sorted({v['expert_id'] for v in jobs}):
        subset=[v for v in jobs if v['expert_id']==e]
        commands.append(Expert(tuple(j['token_id'] for j in subset),0,0,e,len(subset),
                    tuple(j['input_id'] for j in subset),t.rows[0,e],('logical:EXP',),tuple(f"out/{j['task_id']}" for j in subset)))
    w,stats=simulate(p,t,jobs)
    direct=dict(stats={k:v for k,v in stats.items() if k not in ('wall_s','peak_RSS_KiB')},
                records=sorted(w.records,key=lambda r:r['task_id']),links=w.fabric.trace)
    out,backend=EXPAdapter(p,t,1).execute(commands,jobs)
    write('raw/'+name+'.json',dict(commands=[asdict(c) for c in commands],params=p,jobs=jobs,direct=direct,adapter=backend,result=out))
    compare(direct,backend)
    if name=='A04':
        src=P/'cases/P32_G8.json'
        gold=read(src)
        assert p==gold['params']
        compare(gold['channel'],{k:backend['stats'][k] for k in gold['channel']})
        compare(gold['tasks'][0],{k:backend['records'][0][k] for k in gold['tasks'][0]})
    elif name=='A06':
        src=E/'pilot/validation.json'
        gold=read(src)
        compare({k:v for k,v in gold['stats'].items() if k not in ('wall_s','peak_RSS_KiB')},backend['stats'])
        for row in rows(E/'pilot/expert_task_metrics.csv'):
            rec=backend['records'][int(row['task'])]
            assert all(str(rec[k])==v for k,v in row.items())
    else:src=Path('tests/test_expert_die_phase_b.py#QueueContentionTests')
    return dict(id=name,source=str(src),tasks=len(jobs),before_cycles=max(r['end'] for r in w.records),
                after_cycles=out['total_cycles'],before_read_B=stats['physical_weight_payload_bytes'],
                after_read_B=out['internal_read_bytes'],macs=stats['macs'],all_records_stats_links_equal=True)

if __name__=='__main__':
    (O/'raw').mkdir()
    att=resident()
    print('ATT resident exact',flush=True)
    life=lifecycle()
    print('ATT append exact',life,flush=True)
    exp=[]
    for args in [('A04',[[0]],[0],8),('A05',[[0]]*4,[0]*4,8),
                 ('A06',routes('W2',16,2,42,8),arrivals('A1',16,100000,42),4)]:
        exp.append(exp_case(*args))
        print(exp[-1],flush=True)
    num=run()
    assert all(r['allclose'] for layout in num['layouts'].values() for r in layout.values())
    write('adapter_regression_results.json',dict(att=att,lifecycle=life,exp=exp,expert_numeric=num,
          excluded='placement_ns, control_ns, wall_s, peak_RSS_KiB (host only)',scope='local simulation'))
