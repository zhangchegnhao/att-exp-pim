"""Independent FP64 check of page-addressed data and actual fold order."""
from types import SimpleNamespace
from itertools import product
import math
from experiments.common import write_csv,write_json
from att_dram.mapping.checks import historical,Numeric as Base
from att_dram.mapping.placement import index
from att_dram.mapping.supply import check_trace
from att_dram.mapping.api import ExecuteMapping
from att_dram.memory.oracle import invoke
from .execution import *


class Numeric(Base):
    def __init__(self,w,pattern='regular',central=False):
        import torch
        super().__init__(w,config())
        self.pattern,self.central=pattern,central
        self.valid=torch.ones(w.batch,w.length+8,dtype=torch.bool)
        if pattern=='empty':self.valid[:]=False
        if pattern=='mask':
            self.valid[:,::3]=False
            self.valid[:,32:64]=False
        if pattern=='extreme':self.q*=32

    def __call__(self,w,p,sim=None):
        import torch
        from att_dram.functional.smu import State,fold
        from att_dram.functional.pu import words,tree,accumulate
        from att_dram.functional.softmax import bg_softmax
        from att_dram.functional.reference import reference
        from att_dram.experiments.metrics import metrics
        if sim is not None:
            for r,L in enumerate(w.sizes):
                ref=reference(self.q[r:r+1],self.k[r:r+1,:,:L],self.v[r:r+1,:,:L],self.valid[r:r+1,:L])
                y=torch.cat([sim.results[r,w.layer,h,h//w.g] for h in range(w.hq)],1)
                out=metrics(y,ref,self.tol,w.weight)
                assert out['passed'],(w,p.info(),out)
                self.rows.append(dict(pattern=self.pattern,central=self.central,request=r,step=w.step,hq=w.hq,hkv=w.hkv,dim=w.dim,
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
                m,l,weights=bg_softmax(score,self.valid[r:r+1,list(tt)],SimpleNamespace(weight=w.weight,round_sum=True))
                o=accumulate(tree(words(weights.float()[:,:,None,:]*kv[1].T,16)))
                blocks.append(State(j,heads,m,l,o))
                if self.central:
                    for i,h in enumerate(heads):
                        values[r,a.global_block,h]=State(j,(h,),m[:,i:i+1],l[:,i:i+1],o[:,i:i+1])
            if self.central:continue
            x=fold(blocks,2)
            for i,h in enumerate(heads):
                values[r,b,h]=State(j,(h,),x.m[:,i:i+1],x.l[:,i:i+1],x.o[:,i:i+1])
        return values


def gates(d,exe,tmp):
    import torch
    s=config()
    torch.manual_seed(s['study']['seed'])
    torch.set_num_threads(1)
    assert all(s['memory'][k]==v for k,v in invoke(exe).items())
    history=list(historical(s))
    for x in history:
        if x['check'].startswith('02 '):x['cycles']=x['qk']+x['pv']
    for t,expected in [(4,13355),(8,8537)]:
        w=W(8,1,128)
        h=hardware(max_heads=t,query_Bpc=0)
        p=fixed(w,h,4,t)
        old=ExecuteMapping(w,p,h)
        new=Run(w,p,h).run()
        assert new['cycles']==old['metrics']['cycles']==expected
        assert old['resources']['hw_storage_B']==(356976 if t==4 else 474016)
        history.append(dict(check='05 T'+str(t),cycles=expected,storage=old['resources']['hw_storage_B']))
    write_csv(d/'raw/calibration.csv',[dict(x,passed=True) for x in history])
    rows=[]
    for i,(hq,kv,t) in enumerate([(4,4,1),(8,4,2),(8,2,4),(8,1,8),(10,2,4),(12,2,4),(6,2,2),(7,1,4)]):
        for j,name in enumerate(['P0','P1','P2','P3','B4','Barrier','R1']):
            h=hardware(name,stream_limit=2)
            if name=='R1':h['design']='R1'
            w=W(hq,kv,99,batch=2,lengths=(99,81),layout=h['layout'])
            p=choose(w,h,name,n=3,mode=t)
            check=Numeric(w,['regular','mask','empty','extreme'][(i+j)%4],h['central'])
            sim=Run(w,p,h,values=check(w,p))
            sim.run()
            check(w,p,sim)
            rows.extend(dict(r,variant=name) for r in check.rows)
    # Exercise the guarded multi-request path with two temporal batches.
    w=W(8,1,97,batch=4,lengths=(33,65,97,33))
    h=hardware(stream_limit=4)
    p=choose(w,h,n=2,mode=4)
    test=Numeric(w,'mask')
    sim=Run(w,p,h,values=test(w,p))
    sim.run()
    test(w,p,sim)
    rows.extend(dict(r,variant='guarded') for r in test.rows)
    print('numeric',len(rows),flush=True)
    replay=[]
    for name in ('P0','P1','B4','P2','P3','Barrier','S1','S2'):
        h=hardware(name)
        if name in ('S1','S2'):h['supply']=name
        w=W(8,2,129,layout=h['layout'])
        p=choose(w,h,name)
        a=Run(w,p,h,trace=True)
        z=a.run()
        b=Run(w,p,h).run()
        assert z==b,[(k,z[k],b[k]) for k in z if z[k]!=b[k]]
        n=check_trace(a.d,exe,tmp)
        replay.append(dict(variant=name,events=len(a.rows),commands=n,cycles=z['cycles'],passed=True))
        write_csv(d/f'traces/{name}_events.csv',sorted(a.rows,key=lambda x:x['cycle']))
        write_csv(d/f'traces/{name}_commands.csv',a.d.trace)
        write_json(d/f'workloads/{name}_plan.json',dict(workload=w.info(),hardware=h,plan=asdict(p)))
    for name in ('P0','P1'):
        h=hardware(name,stream_limit=2)
        w=W(8,2,31,batch=2,layout=h['layout'])
        check=Numeric(w)
        slow=Device(w,h,trace=True,fast=False)
        fast=Device(w,h)
        for a in [slow,fast]:a.AllocateKVCache(choose(w,h,n=1,hot=True))
        for step in range(4):
            for a in [slow,fast]:
                a.AppendKV()
                a.ExecuteAttention(check if a is slow else None)
                a.ReleaseContext(step==3)
            assert all(slow.last[k]==fast.last[k] for k in slow.last if k!='control_ns')
        assert slow.now==fast.now
        rows.extend(dict(r,variant='append_'+name) for r in check.rows)
        replay.append(dict(variant='append_'+name,events=len(slow.events),commands=check_trace(slow.d,exe,tmp),cycles=slow.now,passed=True))
        write_csv(d/f'traces/append_{name}_commands.csv',slow.d.trace)
        write_csv(d/f'traces/append_{name}_events.csv',sorted(slow.events,key=lambda e:e['cycle']))
    write_csv(d/'raw/functional_regression.csv',rows)
    write_csv(d/'calibration/idram_replay.csv',replay)
    tests=[]
    for layout,t in product('DE',[1,2,4,8]):
        h=hardware(layout=layout)
        w=W(8,1,256,layout=layout)
        p=choose(w,h,n=4,mode=t)
        a=execute(w,p,h,False)[0]
        b=execute(w,p,h)[0]
        assert a==b,[(k,a[k],b[k]) for k in a if a[k]!=b[k]]
        tests.append(dict(layout=layout,mode=t,reference=a['cycles'],accelerated=b['cycles'],fields=len(b),passed=True))
    write_csv(d/'calibration/window_equivalence.csv',tests)
    print('PASS regression',len(history),len(rows),len(replay),len(tests),flush=True)
