"""System-facing single PCH, one layer. Workload sequence length excludes any future append."""
from dataclasses import asdict,replace
from functools import lru_cache
from time import perf_counter_ns
from copy import deepcopy
from collections import Counter
import json
from att_dram.mapping.deployment import SelectMapping as select05
from att_dram.mapping.placement import MappingPlan,Page
from att_dram.memory.append import Buffer,writes
from .model import W,config,hardware,BASE,Run,Memory,ceil,fixed,deploy,baseline,runtime

@lru_cache(None)
def profiles():
    d=BASE/'results'/config()['study']['inherit']/'cost_tables'
    return d/'supply.csv',json.loads((d/'model.json').read_text())

def safe(h,w):
    return dict(h,stream_limit=max(w.batch,h['stream_limit']),
                design='R0' if h['design']=='R1' else h['design'])

def choose(w,h,method='P0',trained=None,n=None,g=None,mode=None,schedule='deployment',hot=False):
    """Reserve all resident pages even when requests must execute in waves."""
    v=safe(h,w)
    t=mode or max(t for t in (1,2,4,8) if t<=min(w.g,h['max_heads']))
    if method=='T1mode':t=1
    if method=='T4mode':t=min(4,t)
    if n:
        p=fixed(w,v,n,t,g,hot=hot)
    elif method in ('B0','B1','B2','Extended','Tuned'):
        limit=h['max_heads']
        bucket=96 if method=='Tuned' or w.length<=256 else 384
        x=trained[f'{limit}-{bucket}-{w.hkv}']
        p=fixed(w,v,x['n'],t,x['bg'])
    elif method=='SSR':
        p=select05(w,{},None,dict(v,selector='Proposed'),*profiles())
    elif method in ('M3','B3'):
        p=baseline(config(),w,v,'M3')
    elif method=='RawM6':
        x=profiles()[1]['static'][str(w.hkv)]
        p=fixed(w,v,x['n'],t,x['bg'])
    else:
        # Keep placement identical across physical and mode ablations.
        std=dict(v,layout='D',design='R0',max_heads=8)
        ref=replace(w,layout='D')
        p=select05(ref,{},None,std,*profiles())
        p=replace(p,mode=t,layout=w.layout)
    sched=runtime(w,p,h) if schedule=='deployment' else schedule
    return replace(p,design=h['design'],schedule=sched,overhead_ns=0)

def meta(w,p,h):
    return len(p.extents)*h['extent_B']+len(p.groups)*h['group_B']+sum(map(len,p.groups))+h['schedule_B']*w.batch+16*h['bank_B']

def verify(w,p,h):
    if p.design!=h['design'] or w.layout!=h['layout'] or p.layout!=w.layout:raise ValueError('hardware capability')
    if h['arch'] not in ('A','D') or h['design'] not in ('R0','R1','R3'):raise ValueError('unsupported design')
    if h['central'] and (h['arch']!='A' or h['pcontexts']<p.mode or h['design']!='R0'):raise ValueError('block export context')
    v=safe(h,w)
    check=deploy(w,replace(p,design=v['design']),v)
    if check.extents!=p.extents:raise ValueError('placement mismatch')
    if h['stream_limit']<1:raise ValueError('no running-state slots')

def subset(w,p,ids,t):
    remap={r:i for i,r in enumerate(ids)}
    ext=tuple(sorted((remap[r],j,k,b,addr) for r,j,k,b,addr in p.extents if r in remap))
    order=tuple(a for r in ids for a in p.groups[r*w.hkv:(r+1)*w.hkv])
    sizes=tuple(w.sizes[r] for r in ids)
    a=replace(w,batch=len(ids),length=max(sizes),lengths=sizes,arrivals=tuple(max(0,w.times[r]-t) for r in ids))
    return a,replace(p,groups=order,extents=ext)

def execute(w,p,h,fast=True):
    verify(w,p,h)
    limit=h['stream_limit']
    ids=sorted(range(w.batch),key=lambda i:(w.times[i],w.sizes[i] if p.schedule=='balanced' else i))
    waves=[ids[i:i+limit] for i in range(0,w.batch,limit)]
    req=[]
    results=[]
    for control in [False,True]:
        d=Memory(config(),h)
        now=0
        for wave,group in enumerate(waves):
            a,b=subset(w,p,group,now)
            sim=Run(a,b,h,control=control,dram=d,start=now,fast=fast)
            z=sim.run()
            if control:
                now+=z
                continue
            results.append(z)
            for r,x in zip(group,sim.requests):
                first=x['first']+now
                end=x['completion']+now
                req.append(dict(request=w.request+r,length=w.sizes[r],arrival=w.times[r],wave=wave,first=first,
                    wait=first-w.times[r],completion=end,latency=end-w.times[r]))
            now+=z['cycles']
    z=results[-1].copy()
    duration=sum(x['cycles'] for x in results)
    for k in z:
        if k in ('tail','T_last_local_state','T_final_output'):continue
        if k.endswith('_peak') or k in ('active_banks','bgs','head_burst'):z[k]=max(x[k] for x in results)
        elif k.endswith(('_occupancy','_util')) or k in ('useful','pu_busy','softmax_active','bandwidth'):
            z[k]=sum(x[k]*x['cycles'] for x in results)/duration
        else:z[k]=sum(x[k] for x in results)
    z['T_last_local_state']=duration-z['tail']
    z['T_final_output']=duration
    z['hit_rate']=z['hit']/z['RD']
    inv=[1/r['latency'] for r in req]
    size=meta(w,p,h)
    ctrl=ceil(size,h['control_Bpc'])
    z.update(local_only=now,increment=duration-now,local_shift=duration-z['tail']-now,
        waves=len(waves),context_deferred=max(0,w.batch-limit),meta_B=size,descriptor_cycles=ctrl,
        cold_cycles=duration+ctrl,allocated_B=len(p.extents)*128*w.dim,padding_B=len(p.extents)*128*w.dim-w.logical,
        query_input_B=w.hq*w.batch*w.dim*2,mean_latency=sum(r['latency'] for r in req)/w.batch,
        max_wait=max(r['wait'] for r in req),fairness=sum(inv)**2/(len(inv)*sum(x*x for x in inv)),
        throughput=w.batch/duration,rps=500000000*w.batch/duration,reuse=w.macs*2/z['read_bytes'],
        logical_reads=w.logical*ceil(w.g,p.mode),command_rate=z['commands']/duration)
    assert z['cycles']==duration==max(x['completion'] for x in req) and z['macs']==w.macs
    assert z['heads']==w.hq*w.batch and z['allocated_B']>=w.logical
    return z,req

class Device:
    """Resident history. Timestamps start at request release. Query arrives at the PCH."""
    def __init__(self,w,h,model='W0',trace=False,fast=True):
        self.w,self.h,self.model=w,h,model
        self.d=Memory(config(),h,[] if trace else None)
        self.buf=Buffer(self.d,h['slots'],16,w.dim)
        self.fast=fast
        self.now=0
        self.phase='new'
        self.trace=trace
        self.steps=[]
        self.plan=None
        self.events=[]

    def AllocateKVCache(self,plan=None):
        if self.phase!='new':raise ValueError('already allocated')
        t=perf_counter_ns()
        self.plan=plan or choose(self.w,self.h)
        verify(self.w,self.plan,self.h)
        self.placement_ns=perf_counter_ns()-t
        self.descriptors=meta(self.w,self.plan,self.h)
        self.phase='resident'
        return self.plan

    def SelectMapping(self):
        if self.plan is None:return self.AllocateKVCache()
        return self.plan

    def AppendKV(self):
        if self.phase!='resident' or self.w.batch>self.h['stream_limit'] or self.w.lengths or any(self.w.times):
            raise ValueError('lockstep append requires admitted equal-length streams')
        p,h=self.plan,self.h
        begin=perf_counter_ns()
        w=replace(self.w,length=self.w.length+1,step=self.w.step+1,residency='append')
        q=deploy(w,replace(p,extents=()),h,p)
        assert set(p.extents)<=set(q.extents)
        self.control_ns=perf_counter_ns()-begin
        self.begin=self.now
        self.before=self.d.stats.copy()
        self.bt=self.buf.stats.copy()
        self.update_B=(len(q.extents)-len(p.extents))*h['extent_B']+h['schedule_B']*w.batch
        self.buf.now=self.now+ceil(self.update_B,h['control_Bpc'])
        token=w.length-1
        for r,j,k,b,x in q.extents:
            if k!=token//32:continue
            page=Page(w,r,j,k,b,x)
            self.buf.command(writes(page,False,[token]),'append_key')
            if page.token:self.buf.command(writes(page,True,[token]),'append_value')
            else:self.buf.push(page.stream,page,token)
        self.w,self.plan,self.now=w,q,self.buf.now
        self.phase='visible'
        return self.now

    def ExecuteAttention(self,numeric=None):
        if self.phase=='resident':
            if self.steps:raise ValueError('append a token before next lifecycle step')
            z,req=execute(self.w,self.plan,self.h,self.fast)
            self.last=dict(z,requests=req,append=0,step_cycles=z['cycles'],write_bytes=0)
            self.phase='complete'
            return self.last
        if self.phase!='visible':raise ValueError('append not visible')
        w,p,h=self.w,self.plan,self.h
        old=deepcopy(self.d)
        ctrl=Run(w,p,h,control=True,dram=old,start=self.now,vtb=self.buf,fast=self.fast).run()
        values=numeric(w,p) if numeric else None
        sim=Run(w,p,h,dram=self.d,start=self.now,vtb=self.buf,values=values,trace=self.trace,fast=self.fast)
        z=sim.run()
        if numeric:numeric(w,p,sim)
        if self.trace:self.events.extend(dict(e,step=w.step) for e in sim.rows)
        diff=self.d.stats-self.before
        extra=self.buf.stats-self.bt
        z.update(step=w.step,length=w.length,append=self.now-self.begin,visible=self.now,
             step_cycles=sim.now-self.begin,completion=sim.now,control_ns=self.control_ns,update_B=self.update_B,
             local_only=ctrl,increment=z['cycles']-ctrl,allocated_B=len(p.extents)*128*w.dim,
             read_total=diff['read_bytes'],write_bytes=diff['write_bytes'],meta_B=meta(w,p,h),
             **{k:extra[k] for k in ('spills','reloads','spill_bytes','reload_bytes','vtb_read_bytes','vtb_write_bytes','flushes')},
             **{'step_'+k:diff[k] for k in ('RD','WR','ACT','PRE','REFab')})
        self.now=sim.now
        self.last=z
        self.phase='complete'
        self.steps.append(z)
        return z

    def ReleaseContext(self,drain=False):
        if self.phase!='complete':raise ValueError('not complete')
        self.phase='resident'
        if not drain:return 0
        self.buf.now=self.now
        self.buf.drain()
        duration=self.buf.now-self.now
        self.now=self.buf.now
        assert not self.buf.active
        self.phase='closed'
        return duration

    def QueryResourceUsage(self):
        from .cost import resources
        return resources(self.h,self.w.dim)[0]

    def ExportPerformanceResult(self):
        from .cost import energy
        z=self.last
        duration=z['step_cycles']
        return dict(metrics=z,requirements=dict(command_pc=sum(z.get('step_'+k,z[k]) for k in ('RD','WR','ACT','PRE','REFab'))/duration,
            read_Bpc=z.get('read_total',z['read_bytes'])/duration,query_input_B=2*self.w.hq*self.w.dim*self.w.batch,
            output_B=z['output_physical'],kv_allocated_B=z['allocated_B'],physical_capacity_B=sum(self.h['uneven']) or self.h['banks']*self.h['capacity'],
            clock_MHz=500,PU_cycles=duration,state_B=z['state_physical'],state_fifo_peak=z['fifo_peak'],
            contexts_peak=z['pcontext_peak'],descriptor_update_B=z.get('update_B',0)),resources=self.QueryResourceUsage(),energy=energy(z,self.w,self.h),
          model=self.model,workload=self.w.info(),functional='structural checks passed; numerical gates in functional_regression.csv',
          evidence='event model, D proxies',placement_ns=self.placement_ns,descriptor_B=self.descriptors,
          available_streams=self.h['stream_limit'],scope='B' if z['append'] else 'A')

def InitializeAttDRAM(workload,hardware_budget=None,model_id='W0',**opts):
    return Device(workload,hardware_budget or hardware(),model_id,**opts)
