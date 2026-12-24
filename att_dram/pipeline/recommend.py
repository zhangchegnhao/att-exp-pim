"""Matched D/E comparisons for several deployable choices and buffered cost weights."""
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from experiments.common import write_csv
from .campaign import evaluate
from .resources import cost


def compare(s,d):
    v=s['matrix']
    raw=d/'raw'
    cases=[]
    # Only vary one resource at a time, then evaluate combinations explicitly.
    for arch in 'ABD':
        for k,values in [('fma',v['lanes']),('gamma',v['gamma']),('exp',v['exp']),('reduction',v['widths']),
                        ('io_pages',[1,2,4]),('queue',v['queues']),('bus',v['buses']),
                        ('arbitration',v['arbitration']),('schedule',['fixed','ready'])]:
            for z in values:
                cases.append((k,dict(arch=arch,contexts=1 if arch=='A' else 2,layout='D',**{k:z})))
    for arch,layout,n in product('ABCD','DE',[128,512,1024,4096]):
        for label,over in [('matched',{}),('compact',dict(gamma='early',queue=4,exp=1,bus=64,fma=1)),
                            ('balanced',dict(gamma='early',queue=4,exp=2,bus=128,fma=2))]:
            cases.append((label,dict(arch=arch,contexts=1 if arch in 'AC' else 2,layout=layout,length=n,**over)))
    rows=[]
    with ProcessPoolExecutor(max_workers=v['workers']) as pool:
        results={}
        for axis,opts in cases:
            ident=tuple(sorted(opts.items()))
            if ident not in results:
                results[ident]=pool.submit(evaluate,s,opts)
        for axis,opts in cases:
            r=results[tuple(sorted(opts.items()))].result()[0]
            rows.append(dict(axis=axis,**r))
    write_csv(raw/'candidate_validation.csv',rows)
    proxy=[]
    for x in rows:
        if x['axis'] not in ('matched','compact','balanced') or x['length']!=1024:
            continue
        for byte,control in product(v['cost_bytes'],v['cost_control']):
            p=cost(s,x,byte,control)
            proxy.append(dict(profile=x['axis'],arch=x['arch'],layout=x['layout'],byte=byte,
                              control=control,proxy=p,cycles=x['acg'],efficiency=1e6/(p*x['acg'])))
    write_csv(raw/'candidate_cost.csv',proxy)
