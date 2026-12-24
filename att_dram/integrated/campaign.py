"""Layered experimental design. Only physical timing-equivalent cases share an execution."""
from collections import defaultdict
import json,hashlib,os,gc
from itertools import product
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from experiments.common import write_csv,write_json
from att_dram.mapping.campaign import uid
from .execution import *
from .fast import load


def point(w,p,h):
    start=perf_counter_ns()
    z,req=execute(w,p,h)
    return dict(metrics=z,requests=req,ns=perf_counter_ns()-start)

def continuous(w,p,h,count):
    a=Device(w,h)
    a.AllocateKVCache(p)
    for _ in range(count):
        a.AppendKV()
        a.ExecuteAttention()
        a.ReleaseContext()
    before=a.d.stats.copy()
    drain=a.buf.now=a.now
    a.buf.drain()
    drain=a.buf.now-drain
    assert not a.buf.active and a.buf.now==sum(x['step_cycles'] for x in a.steps)+drain
    st=a.d.stats
    assert st['write_bytes']==32*st['WR'] and st['read_bytes']==32*st['RD']
    return dict(steps=a.steps,final_plan=asdict(a.plan),summary=dict(total=a.buf.now,drain=drain,
        initial_descriptor=a.descriptors,drain_write=st['write_bytes']-before['write_bytes'],
        **{k:st[k] for k in ('ACT','PRE','RD','WR','REFab','read_bytes','write_bytes','hit')},
        **{k:a.buf.stats[k] for k in ('spills','reloads','spill_bytes','reload_bytes','flushes','vtb_read_bytes','vtb_write_bytes')}))

def task(w,h,p,steps):
    return continuous(w,p,h,steps) if steps else point(w,p,h)

class Campaign:
    def __init__(self,d):
        self.d=d
        self.v=config()['study']
        self.cases=[]
        self.jobs={}
        self.ids={}
        self.results={}
        self.table={}
        self.reject=[]
        self.path=d/'workloads/checkpoints'
        self.path.mkdir(exist_ok=True)

    def add(self,axis,w,name='P0',h=None,steps=0,tag='',**kw):
        if h is None:h=hardware(name)
        w=replace(w,layout=h['layout'])
        start=perf_counter_ns()
        try:
            p=choose(w,h,name,self.table,**kw)
            elapsed=perf_counter_ns()-start
            verify(w,p,h)
        except ValueError as e:
            self.reject.append(dict(axis=axis,method=name,tag=tag,hq=w.hq,hkv=w.hkv,length=w.length,
                 batch=w.batch,capacity=h['capacity'],budget=h['controller_budget_B'],reason=str(e),
                 id=uid([axis,asdict(w),name,h,tag,kw])))
            return
        stamp=perf_counter_ns()
        for _ in range(10):
            if not p.extents:raise ValueError('missing table')
            runtime(w,p,h)
        resident_ns=(perf_counter_ns()-stamp)//10
        spec=dict(w=asdict(w),p=asdict(p),h=h,steps=steps)
        i=uid(spec)
        # Exclude only the physical maximum (not actual width), table budget and
        # stream reservation if they do not change any event or wave boundary.
        timing=dict(h)
        for k in ('max_heads','controller_budget_B','capacity','uneven'):timing.pop(k)
        timing['stream_limit']=min(h['stream_limit'],w.batch)
        key=uid(dict(spec,h=timing))
        self.ids[i]=dict(**spec,timing=key)
        self.jobs.setdefault(key,(w,h,p,steps))
        r=dict(axis=axis,tag=tag,method=name,id=i,timing=key)
        self.cases.append(dict(r,case_id=uid(r),placement_ns=elapsed,resident_ns=resident_ns))
        return key

    def drain(self,pool):
        todo=[]
        for key,job in self.jobs.items():
            if key in self.results:continue
            path=self.path/(key+'.json')
            if path.exists():self.results[key]=json.loads(path.read_text())
            else:todo.append(key)
        def cost(key):
            w,h,p,steps=self.jobs[key]
            return w.macs*max(steps,1)*(1+3/p.mode)*(20 if h['supply']!='S0' else 1)
        work={pool.submit(task,*self.jobs[k]):k for k in sorted(todo,key=cost,reverse=True)}
        print('running',len(work),'total',len(self.jobs),'omitted',len(self.reject),flush=True)
        errors=[]
        for f in as_completed(work):
            k=work[f]
            w,h,p,n=self.jobs[k]
            try:z=f.result()
            except Exception as e:
                import traceback
                print('FAILED',k,w,p.info(),h,n,flush=True)
                traceback.print_exception(e)
                errors.append(k)
                continue
            self.results[k]=z
            file=self.path/(k+'.json')
            temp=file.with_suffix('.part')
            write_json(temp,z)
            temp.replace(file)
            if len(self.results)%40==0 or n or w.length>=32768:
                print('done',len(self.results),k,w.length,n,flush=True)
        if errors:raise RuntimeError(errors)

    def train(self,pool):
        matrix=defaultdict(list)
        for L,kv,limit in product(self.v['train'],self.v['shapes'],(1,4,8)):
            w=W(32,kv,L)
            for n,bg in [(1,1),(2,1),(2,2),(4,1),(4,4),(8,2),(8,4),(16,4)]:
                k=self.add('training',w,'grid',hardware(max_heads=limit),n=n,g=bg,tag=str(limit))
                matrix[f'{limit}-{L}-{kv}'].append((k,n,bg))
        self.drain(pool)
        for key,rows in matrix.items():
            best,n,g=min(rows,key=lambda q:self.results[q[0]]['metrics']['cycles'])
            self.table[key]=dict(n=n,bg=g,timing=best,cycles=self.results[best]['metrics']['cycles'])
        write_json(self.d/'calibration/static.json',self.table)
        print('trained',len(self.table),flush=True)

    def matrix(self):
        v=self.v
        for L,kv in product(v['main_lengths'],v['shapes']):
            w=W(32,kv,L)
            expanded=kv*ceil(L,32)*16+kv*48+272>131072
            for name in v['policies']:
                h=hardware(name)
                if expanded:
                    self.add('base_limit',w,name,h)
                    h=dict(h,controller_budget_B=524288)
                self.add('main',w,name,h,tag='expanded' if expanded else 'base')
        for L,kv in product(v['more_lengths'],v['shapes']):
            w=W(32,kv,L)
            for m in ('P0','B3'):
                self.add('length',w,m)
        for L in (256,1024,4096,16384,32768):
            for kv in ([32,8,4,1] if L<16384 else [8,4,1] if L==16384 else [4,1]):
                w=W(32,kv,L)
                for name in ['P0','RawM6','Extended','M3','Tuned']+(['SSR'] if L<=4096 else []):
                    self.add('mapping',w,name)
        for dim,batch,budget in [(64,1,16777216),(128,4,16777216),(128,1,32768),(256,1,16777216)]:
            w=W(32,4,256,dim=dim,batch=batch)
            for name in ('P0','M3','RawM6','Extended','Tuned'):
                self.add('mapping',w,name,hardware(capacity=budget),tag=f'd{dim}_b{batch}_c{budget}')
        for g in [1,2,3,4,5,6,8,16,32,64]:
            w=W(g,1,128,scope='single_group')
            for name in ('P0','T4mode','T1mode','T4only'):
                h=hardware('B2' if name=='T4only' else name)
                self.add('sharing',w,name,h,n=4)
        for batch in (1,4,8,16):
            for limit in (4,8):
                for policy,slots in [('fixed',1),('provisioned',batch),('running',32//limit),('buffer',1)]:
                    w=W(8,1,128,batch=batch)
                    h=hardware(max_heads=limit,stream_limit=slots)
                    if policy=='buffer' and limit==4:
                        # Same total bytes, retain ports. Surplus funds running states.
                        h['stream_limit']=4
                    for t in ([4,8] if limit==8 else [4]):
                        self.add('context',w,f'H{limit}T{t}',h,n=4,mode=t,tag=policy)
        for scope,top,bw,n in product(['layer','single_group'],v_supply(),(4,8,16,32),(1,2,4,8,16)):
            w=W(8,2,128) if scope=='layer' else W(4,1,512,scope=scope)
            self.add('supply',w,h=hardware(supply=top,link=bw),n=n)
        for n,design in product((1,2,4,8,16),('R0','R1','R3','Barrier')):
            h=hardware('Barrier') if design=='Barrier' else hardware(design=design)
            for L,batch in [(512,1),(128,4)]:
                self.add('reduction',W(8,1,L,batch=batch),design,dict(h,stream_limit=batch),n=n)
        for design in ('R0','R1','R3','Barrier'):
            h=hardware('Barrier') if design=='Barrier' else hardware(design=design)
            self.add('reduction',W(32,4,4096),design,h,n=8)
        for design in ('R0','R3'):
            for field,values in [('srnu',[2,4,8]),('pch',[64,128,256,512]),('pcontexts',[1,2,4,8]),
                ('fifo',[1,2,4,8]),('exp',[1,2,4]),('gamma',['early','late']),('norm',['multiply','fma']),
                ('queue',[1,4,8]),('fma',[1,2,4]),('bus',[64,128,256])]:
                for val in values:
                    h=hardware(design=design,**{field:val})
                    self.add('units',W(8,1,512),design,h,n=16,tag=f'{field}={val}')
        for b in v['batches']:
            for scenario in ('uniform','mixed','offset','hot','uneven'):
                lengths=tuple([33,65,97][i%3] for i in range(b)) if scenario in ('mixed','offset') else ()
                times=tuple(i*700 for i in range(b)) if scenario=='offset' else ()
                w=W(8,1,65,batch=b,lengths=lengths,arrivals=times)
                for provision in ('fixed','provisioned'):
                    h=hardware(stream_limit=1 if provision=='fixed' else b)
                    if scenario=='uneven':h['uneven']=[65536 if i%4==0 else 1048576 for i in range(16)]
                    for sched in v['schedules']:
                        self.add('multi',w,sched,h,n=2,mode=4,hot=scenario=='hot',schedule=sched,tag=provision+'_'+scenario)
        for L in [33,65,97]:self.add('isolated',W(8,1,L),n=2,mode=4)
        for hq,kv in [(4,1),(8,1),(16,1)]:
            for banks in [2,4,8]:
                w=W(hq,kv,65)
                for n in [1,2,4,8]:
                    if n>banks:continue
                    for t in (1,2,4,8):
                        if t<=hq:self.add('oracle',w,'grid',hardware(banks=banks),n=n,mode=t,tag=f'{banks}')
                self.add('oracle',w,'SSR',hardware(banks=banks),tag=f'{banks}')
                self.add('oracle',w,'M3',hardware(banks=banks),tag=f'{banks}')
        for L,count in v['decode']:
            for name in ('P0','P1'):
                w=W(32,4,L)
                self.add('resident',w,name)
                self.add('decode',w,name,steps=count,tag='Qwen3')
        for name in ('P0','P1'):
            for slots in ([1,2,4] if name=='P0' else [1]):
                self.add('decode',W(8,1,128,batch=4),name,hardware(name,stream_limit=4,slots=slots),
                         n=4,hot=True,steps=16,tag='hot')
        for b in (2,4,8):
            w=W(32,4,128,batch=b,lengths=tuple([64,128,192][i%3] for i in range(b)),arrivals=tuple(i*2000 for i in range(b)))
            for slots in (1,4):
                self.add('arrival',w,h=hardware(stream_limit=slots),tag=f'limit{slots}')

    def run(self):
        load()
        profiles()
        with ProcessPoolExecutor(self.v['workers']) as pool:
            self.train(pool)
            self.matrix()
            seen=set()
            self.cases=[x for x in self.cases if x['case_id'] not in seen and not seen.add(x['case_id'])]
            write_json(self.d/'workloads/inputs.json',self.ids)
            write_csv(self.d/'raw/index.csv',self.cases)
            write_csv(self.d/'raw/infeasible.csv',self.reject)
            self.drain(pool)
        print('complete',len(self.cases),len(self.results),flush=True)

def v_supply():return ['S0','S1','S2']
