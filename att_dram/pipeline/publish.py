from pathlib import Path
from xml.etree import ElementTree
import pandas as pd
from PIL import Image
from .campaign import evaluate
from .acg import ACG,IDLE
from experiments.common import write_csv


def extras(s,d):
    raw=d/'raw'
    def get(name):
        return pd.read_csv(raw/(name+'.csv'))
    # Queue trajectories must be obtained from the same clocked event engine.
    events=[]
    for g in (1,4,8):
        sim=ACG(s,dict(group=g,active=min(g,4),length=512,queue=4),True)
        r=sim.run()
        assert r['acg']==get('softmax_queue_statistics').query(
            "group==@g and arrival=='head' and arbitration=='rr'").iloc[0].acg
        for x in sim.logbook:
            if x['event'] in ('QUEUE_IN','QUEUE_OUT','SOFTMAX_REQUEST'):
                events.append(dict(group=g,**x))
    write_csv(d/'traces'/'queue_arrivals.csv',events)
    # Cross-check the best observed block sizes with the strongest shared and
    # independent paths on several histories, without optimizing the mapping.
    rows=[]
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product
    cases=[]
    for arch,layout,b,n in product('ABCD','DE',[32,64,128],[256,1024,4096]):
        cases.append(dict(arch=arch,layout=layout,block=b,length=n,contexts=1 if arch in 'AC' else 2))
    from .recommend import compare
    with ProcessPoolExecutor(max_workers=s['matrix']['workers']) as pool:
        jobs=[pool.submit(evaluate,s,p) for p in cases]
        for job in jobs:
            rows.append(job.result()[0])
    write_csv(raw/'joint_choice.csv',rows)
    compare(s,d)


def publish(s,d):
    extras(s,d)
    from .plots import draw
    from .report import report
    draw(s,d)
    counts={}
    for path in sorted((d/'raw').glob('*.csv')):
        z=pd.read_csv(path)
        counts[path.stem]=len(z)
        assert len(z)
        if 'passed' in z:
            assert z.passed.all()
        if 'initializations' not in z or 'requests' not in z:
            continue
        assert (z.requests==z.initializations+z.merges).all()
        assert (z.gamma_ops==z.merges).all() and (z.fma_ops==129*z.merges).all()
        assert (z.peak_context<=z.contexts).all() and (z.queue_peak<=z.queue).all()
        assert (z.total==z.prefill+z['append']+z.acg+z.final_drain).all()
        assert (z.RD+z.WR==z.hit+z.miss+z.conflict).all()
        assert (z.read_bytes==z.RD*32).all() and (z.write_bytes==z.WR*32).all()
        assert (z.qk+z.pv+z[list(IDLE)].sum(axis=1)==4*z.acg).all()
        assert (z.macs==z.group*z.streams*256*(z.length*z.decode.clip(lower=1)+z.decode*(z.decode+1)//2)).all()
        for k in ('useful','bus_util','context_util','hidden_ratio','smu_busy','pu_busy','soft_busy','gather_util','fma_util'):
            assert z[k].between(0,1).all(),(path,k)
    for i in range(1,21):
        figs=list((d/'figures').glob(f'fig{i:02}_*.png'))
        assert len(figs)==1
        for file in figs:
            Image.open(file).verify()
            assert ElementTree.parse(file.with_suffix('.svg')).getroot().tag.endswith('svg')
            assert len(pd.read_csv(file.with_suffix('.csv')))
    report(s,d,counts)
    return counts
