"""Calibration gates. Runtime IDRAM command replay plus numerical and address checks."""
import csv
import json
import random
from dataclasses import replace
from pathlib import Path

from experiments.common import write_csv
from att_dram.experiments.audit import sha
from att_dram.microarchitecture.model import HW, Mode
from att_dram.microarchitecture.simulator import measure
from .oracle import invoke
from .layout import Layout
from .timing import DRAM
from .joint import read_case
from .append import Buffer, dynamic
from .settings import BASE


def replay(exe,tmp,trace):
    cmds = [x for x in trace if x['op'] in ('ACT','PRE','RD','WR','REFab')]
    path = tmp/'commands.txt'
    path.write_text(''.join(f"{x['tick']+1} {x['op']} {x['address']}\n" for x in cmds))
    accepted = invoke(exe,path)['accepted']
    assert accepted==len(cmds)
    return accepted


def micro(spec,exe,tmp,dest):
    v,m = spec['matrix'],spec['memory']
    rng = random.Random(v['seed'])
    n = v['micro_requests']
    b,row = m['burst'],m['row']
    inputs = {
        'same_row': [(0,i*b%row,False) for i in range(n)],
        'alternating': [(0,i%2*row,False) for i in range(n)],
        'sequential': [(0,i*b,False) for i in range(n)],
        'random_column': [(0,rng.randrange(row//b)*b,False) for i in range(n)],
        'write': [(0,i*b,True) for i in range(n)],
        'scatter': [(0,i*row+b,True) for i in range(n)],
        'mixed': [(0,i*b,bool(i%2)) for i in range(n)],
        'parallel': [(i%m['banks'],i//m['banks']*b,False) for i in range(n)],
        'stream': [(0,i*b,False) for i in range(v['micro_stream'])],
    }
    results=[]
    for name,requests in inputs.items():
        for link in (v['links'] if name=='stream' else [m['link']]):
            trace=[]
            d = DRAM(dict(m,link=link),trace)
            d.label = name
            d.submit([(*x,None) for x in requests],0,'fifo')
            accepted = replay(exe,tmp,trace)
            s = d.summary()
            assert s['RD']+s['WR']==len(requests) and s['peak_queue']<=d.limit
            if name in ('same_row','random_column'):
                assert s['ACT']==1 and s['hit']==n-1
            if name=='alternating':
                assert s['ACT']>=n and s['hit']==0
            if name=='mixed':
                assert s['turnarounds']==n-1
            if name=='parallel':
                assert [e['tick'] for e in trace if e['op']=='ACT'][1]<m['nRCDRD']
            if name=='stream':
                assert s['REFab']>0
            cycles = d.link/d.pu
            results.append(dict(test=name,link=link,requests=len(requests),cycles=cycles,
                sustained_bw=len(requests)*b/cycles,idram_accepted=accepted,passed=True,**s))
            if name!='stream':
                write_csv(dest/'traces'/('micro_'+name+'.csv'),trace)
    return results


def baseline(spec):
    h = HW(**spec['pu'])
    with (BASE/'results'/spec['previous'][1]/'raw/pu_performance.csv').open() as f:
        for row in csv.DictReader(f):
            if int(row['g'])!=spec['matrix']['group']:
                continue
            mode = Mode(row['pu'],int(row['reuse']))
            old = measure(h,mode,int(row['g']),h.block)
            fields = ('macs','useful_kv_bytes','kv_words','transferred_kv_bytes','qk_cycles','pv_cycles','total_cycles')
            assert all(old[k]==int(row[k]) for k in fields)
            yield dict(mode=mode.label,passed=True,**{k:old[k] for k in fields})


def numeric(spec):
    import torch
    from att_dram.experiments.cases import matrix,inputs
    from att_dram.experiments.metrics import metrics
    from att_dram.functional.attention import attention
    from att_dram.functional.kv_layout import KVCache
    from att_dram.functional.reference import reference
    from att_dram.microarchitecture.calibration import replay as replay_pu
    from att_dram.functional.smu import State
    from att_dram.functional.srnu import normalize
    torch.set_num_threads(1)
    old = json.loads((BASE/'results'/spec['previous'][0]/'manifest.json').read_text())['configuration']
    m,v = spec['memory'],spec['matrix']
    h = HW(**spec['pu'])
    length = max(v['append_checks'])
    # Keep the exact input prefix of a KV group from each original baseline.
    for case in matrix(old):
        if case.name!='baseline' or case.c.pu!='temporal' or case.c.weight!='fp16':
            continue
        q,k,val,_ = inputs(case,old['validation'])
        g = case.c.ratio
        q,k,val = q[:,:g], k[:,:1],val[:,:1]
        c = replace(case.c,heads=g,kv_heads=1)
        refs = {n:reference(q,k[:,:,:n],val[:,:,:n]) for n in range(1,length+1)}
        for name in v['layouts']:
            a = Layout(name,h.dim,h.block,h.tile,length,h.word,m)
            # Inverse maps, no aliasing within or across K/V and KV identities.
            addresses = []
            for kind in (0,1):
                p = torch.tensor([[a.address(kind,t,f) for f in range(h.dim)] for t in range(length)])
                addresses.append(p)
                for t in range(length):
                    for f,addr in enumerate(p[t].tolist()):
                        assert a.inverse(addr)==(kind,t,f)
            ka,va = addresses
            unique,idx = torch.unique(torch.stack(addresses),return_inverse=True)
            assert len(unique)==length*h.dim*2
            kidx,vidx = idx
            for strategy in (['scatter'] if a.token else ['scatter','full','partial']):
                # A shadow store holds only committed elements. Never copy a
                # dirty bypass into the committed tensor until its actual flush.
                shadow = {}
                size = a.T if strategy=='full' else min(a.T,min(v['token_tiles']))
                stream = Buffer(DRAM(m),1,size,h.dim,shadow=shadow)
                physical = torch.full((len(unique),),torch.nan,dtype=torch.half)
                index = {x:i for i,x in enumerate(unique.tolist())}
                for i in range(length):
                    physical[kidx[i]] = k[0,0,i]
                    if strategy=='scatter':
                        physical[vidx[i]] = val[0,0,i]
                    else:
                        stream.push((0,0),a,i,val[0,0,i])
                        for addr,x in shadow.items():
                            assert physical[index[addr]].isnan()
                            physical[index[addr]] = x
                        shadow.clear()
                    n = i+1
                    kk = physical[kidx[:n]]
                    vv = physical[vidx[:n]]
                    for pool in stream.pages.values():
                        for page in pool.values():
                            for t,x in page.entries:
                                if t in page.dirty:
                                    assert vv[t].isnan().all()
                                    vv[t]=x
                    assert torch.equal(kk,k[0,0,:n]) and torch.equal(vv,val[0,0,:n])
                    for r in (v['modes'][:3] if n in v['append_checks'] else [v['reuse']]):
                        modes = tuple((w,p) for w,p in c.spatial_modes if p<=r)
                        cfg = replace(c,max_active=r,spatial_modes=modes,tile=a.step)
                        cache = KVCache(cfg,1).append(kk[None,None],vv[None,None])
                        y,count,_ = attention(q,cache)
                        assert count.qk_macs==count.pv_macs==n*g*h.dim
                        result = metrics(y,refs[n],old['tolerances'],'fp16')
                        assert result['passed']
                        if n==h.block:
                            buf = next(cache.blocks(0))[1]
                            numbers = replay_pu(replace(h,tile=a.step),Mode('temporal',r),g,buf,q[0],cfg)
                            out = normalize(State(0,tuple(range(g)),*numbers))
                            assert torch.equal(out,y)
                        yield dict(layout=name,attention=case.c.attention,g=g,mode='T'+str(r),length=n,
                            seed=case.seed,strategy=strategy,bypassed=len(stream.active),roundtrip=True,
                            qk_macs=count.qk_macs,pv_macs=count.pv_macs,**result)
                stream.drain()
                for addr,x in shadow.items():
                    assert physical[index[addr]].isnan()
                    physical[index[addr]]=x
                assert torch.equal(physical[vidx],val[0,0,:length])


def gates(spec,exe,tmp,dest):
    root = dest/'raw'
    for name in spec['previous']:
        p = BASE/'results'/name
        manifest = json.loads((p/'manifest.json').read_text())
        assert manifest['passed']
        for k,x in manifest['output_sha256'].items():
            assert sha(p/k)==x,k
        for k,x in manifest['source_sha256'].items():
            assert sha(BASE.parent/k)==x,k
    write_csv(root/'dram_calibration.csv',micro(spec,exe,tmp,dest))
    write_csv(root/'pu_regression.csv',list(baseline(spec)))
    h,m,v = HW(**spec['pu']),spec['memory'],spec['matrix']
    g,r = v['group'],v['reuse']
    cmd,pu,steps = [],[],[]
    row = dynamic(m,h,'D',h.tile-1,2,g,r,'full',commands=cmd,pu_trace=pu,save=steps)
    assert row['bypass_bytes'] and row['flush_count']
    checked = replay(exe,tmp,cmd)
    assert checked==sum(row[k] for k in ('ACT','PRE','RD','WR','REFab'))
    write_csv(dest/'traces'/'dram_commands.csv',cmd)
    write_csv(dest/'traces'/'pu_execution.csv',pu)
    write_csv(dest/'traces'/'dynamic_append.csv',steps)
    write_csv(root/'joint_calibration.csv',[dict(idram_accepted=checked,**row)])
    numeric_rows = list(numeric(spec))
    assert len({x['attention'] for x in numeric_rows})==3
    write_csv(root/'functional_regression.csv',numeric_rows)
    print('Calibration passed',len(numeric_rows),'numerical rows,',checked,'joint commands',flush=True)
