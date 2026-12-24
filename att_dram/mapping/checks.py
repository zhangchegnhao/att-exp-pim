"""Read-only historical regressions, mapped numeric execution and credit stress."""
import csv,json,math
from dataclasses import replace
from collections import Counter
from types import SimpleNamespace
from experiments.common import write_csv
from att_dram.experiments.audit import sha
from att_dram.memory.settings import BASE
from att_dram.memory.checks import baseline
from att_dram.pipeline.acg import ACG
from att_dram.reduction.model import Model
from att_dram.reduction.resources import inventory
from .placement import AttentionWorkload,index,deploy
from .engine import Execution
from .policy import fixed
from .supply import check_trace,micro
from .decode import sequence


def historical(s):
    for name in s['previous']:
        path=BASE/'results'/name
        m=json.loads((path/'manifest.json').read_text())
        assert m['passed'] and all(sha(path/k)==v for k,v in m['output_sha256'].items())
        assert all(sha(BASE.parent/k)==v for k,v in m['source_sha256'].items())
        yield dict(check=name,verified=len(m['output_sha256']))
    old=lambda n:json.loads((BASE/'results'/s['previous'][n]/'resolved_config.json').read_text())
    for z in baseline(old(2)):
        yield dict(check='01 '+z['mode'],**z)
    for layout,y in [('D',1472),('E',1359)]:
        z=ACG(old(3),dict(length=32,layout=layout,disable_bg=True)).run()
        assert z['qk']==1349 and z['pv']==y and z['RD']==512
        yield dict(check='02 '+layout,qk=z['qk'],pv=z['pv'],RD=z['RD'])
    for arch,expected in [('A',50077),('D',49680)]:
        p=Model(s,dict(participants=4,baseline=True,arch=arch),legacy=True)
        t=p.run()
        assert t==expected and p.d.stats['read_bytes']==524288
        yield dict(check='03 '+arch,cycles=t,bytes=p.d.stats['read_bytes'])
    for n,t in [(4,50015),(8,49648),(16,50406)]:
        assert Model(s,dict(participants=n,baseline=True)).run()==t
        yield dict(check='04 local',banks=n,cycles=t)
    for dataset in ['reduction_architecture','t4_t8_reduction']:
        with (BASE/'results'/s['previous'][4]/'raw'/(dataset+'.csv')).open() as f:
            for x in csv.DictReader(f):
                if x['design'] not in ('R0','R3') or x['arch']!='A':continue
                opts=dict(design=x['design'],**{k:int(x[k]) for k in ('group','active','participants','length')})
                p=Model(s,opts)
                z=p.run()
                rec={k:z[k] for k in 'T_coupled local_merges read_bytes macs state_physical tail bg_merges pch_merges'.split()}
                rec['additional_B']=inventory(s,vars(p.c))['additional_B']
                assert all(int(x[k])==v for k,v in rec.items())
                yield dict(check='04 '+dataset,**opts,**rec)


class Numeric:
    def __init__(self,w,s):
        import torch
        self.rows=[]
        self.tol=json.loads((BASE/'results'/s['previous'][0]/'manifest.json').read_text())['configuration']['tolerances']
        self.q=torch.randn(w.batch,w.hq,w.dim).half()
        self.k,self.v=torch.randn(2,w.batch,w.hkv,w.length+8,w.dim).half()

    def __call__(self,w,p,sim=None):
        import torch
        from att_dram.functional.smu import State,fold
        from att_dram.functional.pu import words,tree,accumulate
        from att_dram.functional.softmax import bg_softmax
        from att_dram.functional.reference import reference
        from att_dram.experiments.metrics import metrics
        if sim is not None:
            for r,L in enumerate(w.sizes):
                ref=reference(self.q[r:r+1],self.k[r:r+1,:,:L],self.v[r:r+1,:,:L])
                y=torch.cat([sim.results[r,w.layer,h,h//w.g] for h in range(w.hq)],1)
                out=metrics(y,ref,self.tol,w.weight)
                assert out['passed'],(w,p.info(),out)
                self.rows.append(dict(request=r,step=w.step,hq=w.hq,hkv=w.hkv,dim=w.dim,
                    attention=w.kind,length=L,**p.info(),**out))
            return
        values={}
        shadow={}
        # Materialize only the feature values at actual physical byte addresses.
        pages=index(w,p)
        for (r,j,b),aa in pages.items():
            for a in aa:
                for t in range(a.global_block*32,min((a.global_block+1)*32,w.sizes[r])):
                    for is_v,tensor in [(False,self.k),(True,self.v)]:
                        for f,value in enumerate(tensor[r,j,t].tolist()):
                            addr=a.address(is_v,t,f)
                            assert addr not in shadow and addr//16777216==b
                            shadow[addr]=value
        assert len(shadow)*2==w.logical
        for (r,j,b),aa in pages.items():
            blocks=[]
            heads=tuple(range(j*w.g,(j+1)*w.g))
            for a in aa:
                tt=range(a.global_block*32,min((a.global_block+1)*32,w.sizes[r]))
                kv=[torch.tensor([[shadow[a.address(is_v,t,f)] for f in range(w.dim)] for t in tt]) for is_v in (False,True)]
                q=self.q[r:r+1,j*w.g:(j+1)*w.g].float()
                score=accumulate(tree(words(q[:,:,None,:]*kv[0],16)))/math.sqrt(w.dim)
                m,l,weights=bg_softmax(score,torch.ones(1,len(tt),dtype=torch.bool),SimpleNamespace(weight=w.weight,round_sum=True))
                o=accumulate(tree(words(weights.float()[:,:,None,:]*kv[1].T,16)))
                blocks.append(State(j,heads,m,l,o))
            x=fold(blocks,2)
            for i,h in enumerate(heads):
                values[r,b,h]=State(j,(h,),x.m[:,i:i+1],x.l[:,i:i+1],x.o[:,i:i+1])
        return values


def gates(s,exe,tmp,dest):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(s['matrix']['seed'])
    rows=list(historical(s))
    print('Historical checks',len(rows),flush=True)
    supply=micro(s,dest,exe,tmp)
    print('Supply microbenchmarks',len(supply),flush=True)
    funcs=[]
    for i,(hq,hkv,t) in enumerate([(4,4,1),(8,4,2),(8,2,4),(8,1,8),(10,2,4),(12,2,4),(6,2,2),(8,1,4)]):
        for design in ['R0','R3']:
            for sh in ['cyclic','contiguous']:
                layout='E' if (i+int(sh=='cyclic'))%2 else 'D'
                hw=dict(s['hardware'],stream_limit=2,layout=layout,design=design,supply=['S0','S1','S2'][i%3])
                w=AttentionWorkload(hq,hkv,99,batch=2,lengths=(99,81),layout=layout)
                p=fixed(w,hw,3,t,shard=sh)
                numeric=Numeric(w,s)
                sim=Execution(s,w,p,hw,trace=True,values=numeric(w,p))
                z=sim.run()
                numeric(w,p,sim)
                funcs.extend(numeric.rows)
                count=check_trace(sim.d,exe,tmp)
                rows.append(dict(check='mapped',hq=hq,hkv=hkv,**p.info(),commands=count,cycles=z['cycles']))
    for layout in 'DE':
        w=AttentionWorkload(8,2,31,batch=2,layout=layout)
        hw=dict(s['hardware'],layout=layout,stream_limit=2)
        numeric=Numeric(w,s)
        z,steps,d=sequence(s,hw,w,fixed(w,hw,1,4,hot=True),3,trace=True,validate=numeric)
        funcs.extend(numeric.rows)
        rows.append(dict(check='append '+layout,commands=check_trace(d,exe,tmp),cycles=z['total']))
        write_csv(dest/'traces'/('append_'+layout+'.csv'),d.trace)
    for top in s['matrix']['topologies']:
        w=AttentionWorkload(4,1,512,batch=4)
        hw=dict(s['hardware'],supply=top,stream_limit=4,pcontexts=1,fifo=1,remote=1,design='R3')
        p=fixed(w,hw,16,4,schedule='interleaved')
        sim=Execution(s,w,p,hw,trace=True)
        z=sim.run()
        assert z['pcontext_peak']==z['remote_peak']==z['fifo_peak']==1
        rows.append(dict(check='credit '+top,commands=check_trace(sim.d,exe,tmp),cycles=z['cycles']))
    for cap in (1,4):
        hw=dict(s['hardware'],pcontexts=cap)
        w=AttentionWorkload(32,8,96)
        sim=Execution(s,w,fixed(w,hw,4,4,4),hw,trace=True)
        z=sim.run()
        rows.append(dict(check='ordered admission',pcontexts=cap,commands=check_trace(sim.d,exe,tmp),cycles=z['cycles']))
    for design,t in [('R0',52478),('R3',51457)]:
        w=AttentionWorkload(4,1,1024)
        hw=dict(s['hardware'],design=design)
        z=Execution(s,w,fixed(w,hw,16),hw).run()
        assert z['cycles']==t and z['state_physical']==(68608 if design=='R0' else 42496)
        rows.append(dict(check='remapped '+design,cycles=t,state_physical=z['state_physical']))
    for bad in [dict(max_heads=2),dict(capacity=1024),dict(fifo=0),dict(design='R0')]:
        try:deploy(w,fixed(w,hw,16),dict(hw,**bad))
        except ValueError:rows.append(dict(check='reject '+str(bad)))
        else:raise AssertionError(bad)
    write_csv(dest/'raw/functional_regression.csv',funcs)
    write_csv(dest/'raw/calibration.csv',[{**row,'passed':True} for row in rows])
    print('PASS gates',len(rows),len(funcs),flush=True)
    return supply
