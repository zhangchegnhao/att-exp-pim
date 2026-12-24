"""Additional paired runs on identical silicon, kept separate from model training."""
from dataclasses import asdict,replace
from itertools import product
from pathlib import Path
from experiments.common import write_csv,write_json
from .api import execute
from .campaign import uid
from .decode import sequence
from .placement import AttentionWorkload,deploy
from .policy import fixed
from .resources import hardware


def paired(s,d):
    rows=[]
    plans={}
    steps=[]
    # Both access paths are provisioned for every member of the pair.
    hw=dict(s['hardware'],dual_layout=True,stream_limit=4)
    for n,batch,shard in product([1,4],[1,4],['cyclic','contiguous']):
        for layout in 'DE':
            for kind in ['static','decode']:
                w=AttentionWorkload(4,1,129 if kind=='static' else 95,batch=batch,layout=layout)
                p=fixed(w,hw,n,4,shard=shard,hot=True)
                res=hardware(s,w,p,hw)
                item=dict(workload=asdict(w),plan=asdict(p),hardware=hw,kind=kind,
                          steps=0 if kind=='static' else 4)
                i=uid(item)
                plans[i]=item
                if kind=='static':
                    z,_,_,_=execute(s,w,p,hw)
                    metrics=dict(total=z['cycles'],read_bytes=z['read_bytes'],write_bytes=z['WR']*32,
                                 attention=z['cycles'],append=0,drain=0)
                else:
                    metrics,history,_=sequence(s,hw,w,p,4)
                    for h in history:steps.append(dict(id=i,**h))
                    assert metrics['total']==sum(h['step_cycles'] for h in history)+metrics['drain']
                    for k in range(1,5):
                        old=p
                        p=deploy(replace(w,length=w.length+k),replace(p,extents=()),hw,old)
                        assert set(old.extents)<=set(p.extents)
                    plans[i]['final_extents']=p.extents
                rows.append(dict(id=i,kind=kind,layout=layout,shard=shard,n=n,batch=batch,
                    hw_storage_B=res['hw_storage_B'],proxy=res['proxy1'],**metrics))
    assert len({row['hw_storage_B'] for row in rows})==len({row['proxy'] for row in rows})==1
    write_csv(d/'raw/iso_layout.csv',rows)
    write_csv(d/'raw/iso_layout_steps.csv',steps)
    write_json(d/'mapping_plans/iso_layout.json',plans)


def contention(s,d):
    """Make round-robin, block and head order observable with multiple blocks per bank."""
    hw=dict(s['hardware'],stream_limit=8)
    w=AttentionWorkload(8,1,129,batch=8,lengths=(129,161,193,129,161,193,129,161))
    rows=[]
    plans={}
    for schedule in s['matrix']['schedules']:
        p=fixed(w,hw,2,4,schedule=schedule,hot=True)
        item=dict(workload=asdict(w),plan=asdict(p),hardware=hw)
        i=uid(item)
        plans[i]=item
        z,res,req,loads=execute(s,w,p,hw)
        rows.append(dict(id=i,schedule=schedule,cycles=z['cycles'],mean_latency=z['mean_latency'],
                         max_wait=z['max_wait'],fairness=z['fairness'],throughput=z['throughput'],
                         meta_B=res['meta_B'],hw_storage_B=res['hw_storage_B']))
        plans[i]['requests']=req
    write_csv(d/'raw/schedule_contention.csv',rows)
    write_json(d/'mapping_plans/schedule_contention.json',plans)
