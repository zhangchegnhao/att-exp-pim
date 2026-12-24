"""Integrated scheduling around the immutable 00–05 primitives."""
from collections import Counter,defaultdict
from dataclasses import replace,asdict
from pathlib import Path
from functools import lru_cache
from heapq import heappop
from copy import copy
import json,yaml
from att_dram.mapping.api import settings,AttentionWorkload as W
from att_dram.mapping.policy import fixed,baseline,runtime
from att_dram.mapping.placement import deploy
from att_dram.mapping.engine import Execution,MappedBank
from att_dram.pipeline.bank import Bank
from att_dram.pipeline.memory import Engine
from att_dram.microarchitecture.model import ceil,Port
from att_dram.reduction.state import State,StateDescriptor
from att_dram.reduction.stats import summarize
from att_dram.memory.settings import BASE
from .fast import Memory,Window

CONFIG=BASE/'configs/integrated_validation.yaml'

@lru_cache(None)
def config():
    spec=settings()
    v=yaml.safe_load(CONFIG.read_text())
    path=BASE/'results'/v['inherit']
    y=yaml.safe_load((path/'final_att_dram_candidate.yaml').read_text())
    assert y['hardware']==dict(spec['hardware'],selector='M6')
    assert y['pu']==dict(spec['pu'],bw=32)
    for k in ('queue','gamma','exp','fma','bus','state_width','srnu','fifo','pcontexts','norm','arch'):
        assert y['bank_acg'][k]=={**spec['pipeline'],**spec['default']}[k]
    assert y['memory']==dict(spec['memory'],banks=16,gather=4096)
    return dict(spec,candidate=y,study=v)

def hardware(name='P0',**changes):
    y=config()['candidate']
    h=dict(y['hardware'],arch='A',central=False,barrier=False,query_Bpc=config()['study']['query_Bpc'],
           srnu=4,exp=2,queue=4,norm='multiply',gamma='early',fma=2,bus=128)
    h.update({'B0':dict(max_heads=1),'B2':dict(max_heads=4),'B4':dict(central=True,pcontexts=8),
        'P1':dict(layout='E'),'P2':dict(design='R3'),'P3':dict(arch='D'),'Barrier':dict(barrier=True)}.get(name,{}))
    h.update(changes)
    return h

class IntegratedBank(MappedBank):
    qtag=None
    def launch(self,t,kind,j):
        s=self.sim
        p=s.host
        assert not self.pu and not self.remote_busy
        self.pu=(kind,j,t)
        self.switch(t,kind)
        j.delivery=0
        if kind=='qk':
            self.occupancy(t)
            j.slot=self.free.pop(0)
            self.live.append(j)
            self.occupancy(t)
            self.qcount+=1
            self.starts.append(t)
            j.start=t
            for page in ('score','weight','output'):s.life(j,page,'ALLOCATED',t)
            for page in ('score','weight'):s.life(j,page,'PRODUCING',t)
            key=(j.stream,j.base)
            if p.hw05['query_Bpc'] and self.qtag!=key:
                a=max(t,p.query_free)
                size=2*j.r*s.hw.dim
                p.query_free=a+ceil(size,p.hw05['query_Bpc'])
                j.delivery=p.query_free-t
                p.m['query_B']+=size
                p.m['query_wait']+=j.delivery
                s.log(j,'QUERY_UNICAST',a,p.query_free-a,payload=size)
                self.qtag=key
        else:
            assert j.qdone and j.weights==j.r and not j.pstarted
            self.pcount+=1
            j.pstarted=True
            s.life(j,'weight','CONSUMING',t)
            s.life(j,'output','PRODUCING',t)
            s.pending[j.stream]=p.vtb.pending(j.layout) if p.vtb else ()
        if j.delivery:s.at(t+j.delivery,self.start_engine,kind,j)
        else:self.start_engine(t,kind,j)

    def start_engine(self,t,kind,j):
        s=self.sim
        s.log(j,kind.upper()+'_START',t,0)
        if s.host.fast and j.n==32 and not (kind=='pv' and s.pending[j.stream] and
            any(b==self.id and x//32==j.global_block for b,x in s.pending[j.stream])):
            Window(j,kind,t)
            return
        if j.r&(j.r-1):
            proxy=copy(j)
            proxy.r=self.c.active
            u=Engine(proxy,kind,t)
            u.j=j
            u.g=j.r
            u.ingress=Port(32,False)
            u.context_ready=u.ingress.book(0,j.r*(32 if u.pv else s.hw.dim)*2)
        else:u=Engine(j,kind,t)
        u.start(t)

    def finish(self,t,j,kind,stats):
        stats['operand']+=j.delivery
        super().finish(t,j,kind,stats)

    def prepare(self,t):
        if not self.sim.host.central:super().prepare(t)

    def next_task(self,t):
        todo=super().next_task(t)
        if todo and todo[0]=='qk' and self.sim.host.central and self.owned:
            self.switch(t,'state_hold')
            return
        return todo

    def merge(self,t):
        p=self.sim.host
        if not p.central:return super().merge(t)
        if self.owned or not self.live or not self.live[0].pdone:return
        j=self.live[0]
        assert not self.owned and not self.pu
        self.sim.life(j,'output','CONSUMING',t)
        self.stats['initializations']+=j.r
        self.owned.update(range(j.r))
        for k in range(j.r):
            def release(now,k=k):
                self.owned.remove(k)
                if not self.owned:
                    self.sim.life(j,'output','RELEASED',now)
                    self.occupancy(now)
                    self.live.remove(j)
                    self.free.append(j.slot)
                    self.occupancy(now)
                    self.finished+=1
                    self.end=now
                    self.wake(now)
            p.ready(t,self.id,j,k,release)
        self.switch(t,'state_hold')

class Run(Execution):
    def __init__(self,w,p,h,control=False,trace=False,values=None,dram=None,start=0,vtb=None,fast=True):
        s=config()
        self.central=h['central']
        self.fast=fast and not trace and h['supply']=='S0' and w.dim==128 and h['gather']==4096
        self.query_free=start
        opts={k:h[k] for k in ('srnu','exp','queue','norm','gamma','fma','bus')}
        s=dict(s,default=dict(s['default'],**opts))
        if dram is None:dram=Memory(s,h,[] if trace else None)
        assert not self.fast or isinstance(dram,Memory)
        super().__init__(s,w,p,h,control,trace,values,dram,start,vtb)
        self.c.arch=h['arch']
        self.c.contexts=1 if self.c.arch=='A' else 2
        for g in self.groups:g.banks=[IntegratedBank(g,g.g*4+i) for i in range(4)]
        self.banks=[b for g in self.groups for b in g.banks]

    def assign(self):
        super().assign()
        if self.central:
            assert self.c.design=='R0' and self.c.pcontexts>=self.c.active
            self.count=0
            for key,fold in self.upper.items():
                fold.count=ceil(self.w.sizes[key[0]],32)
                self.count+=fold.count

    def ready(self,t,b,j,k,release):
        if not self.central:return super().ready(t,b,j,k,release)
        r,h,kv=j.stream,j.base+k,j.layout.kv
        key=(r,self.w.layer,h,kv)
        block=j.global_block
        assert (key,block) not in self.local
        self.local[key,block]=t
        mask=((1<<j.n)-1)<<(block*32)
        desc=StateDescriptor(*key,0,0,b//4,b%4,1<<b,1,True,mask,k*self.size,-1)
        def retire(now):
            self.m['residency']+=now-t
            self.m['max_residency']=max(self.m['max_residency'],now-t)
            release(now)
        x=State(desc,b,t,retire,data=None if self.values is None else self.values[r,block,h])
        self.emit(t,'BLOCK_STATE_READY',x,src=b,block=block)
        if self.c.baseline:x.free(self,t)
        else:self.submit_leaf(t,x)

    def submit_leaf(self,t,x):
        # A partially opened fold can hold every PCH slot while a different
        # request owns the Bank slot needed by its missing contributor. For
        # concurrent temporal groups, open only complete per-head fan-ins.
        # State payloads stay in their original Bank slots until transfer.
        if self.hw05['barrier'] or (self.w.batch>1 and self.w.g>self.plan.mode
                                    and not self.central and self.c.design=='R0'):
            key=x.desc.key
            pending=self.pending_heads[key]
            pending.append(x)
            if len(pending)==len(self.routes[key[0],key[3]]):
                for a in pending:super().submit_leaf(t,a)
                pending.clear()
        else:super().submit_leaf(t,x)

    def run(self):
        self.dispatch_plan()
        while self.events:
            t,_,fn,args=heappop(self.events)
            self.now=t
            fn(t,*args)
        self.d.sync()
        for b in self.banks:
            b.switch(self.now,'idle')
            assert b.finished==len(b.plan) and not(b.live or b.owned or b.remote_queue or b.remote_busy),(self.plan.info(),b.id,b.finished,len(b.plan),b.owned)
        assert not self.pending_fold and not any(self.pending_heads.values())
        assert len(self.local)==self.count and all(not c.wait and not c.held for c in self.pools())
        assert not any(g.bg.requests for g in self.groups)
        if self.c.baseline:return max(self.local.values())-self.start
        w=self.w
        assert set(self.final)==set(self.expected) and self.now==max(self.final.values())
        assert self.m['bg_merges']+self.m['pch_merges']==self.count-len(self.final)
        assert self.m['cross_exp']+self.m['empty_bypass']==self.count-len(self.final)
        z=summarize(self)
        duration=self.now-self.start
        stats=self.d.stats-self.before
        banks=sum((b.stats for b in self.banks),Counter())
        bg=sum((g.stats for g in self.groups),Counter())
        assert z['macs']==w.macs and z['local_merges']+self.count==sum(ceil(L,32)*w.hq for L in w.sizes)
        assert stats['read_bytes']==32*stats['RD'] and z['output_payload']==w.hq*w.dim*4*w.batch
        self.requests=[dict(request=w.request+r,arrival=w.times[r],length=w.sizes[r],
            first=min(j.start for b in self.banks for j in b.plan if j.stream==r)-self.start,
            completion=max(t for k,t in self.final.items() if k[0]==r)-self.start) for r in range(w.batch)]
        fields='T_last_local_state T_final_output tail state_count heads state_payload state_physical state_packets header_bytes padding bg_state_physical pch_state_physical local_merges bg_merges pch_merges local_fma_ops pch_ops bg_ops bank_ops rec_ops mul_ops cross_exp pcontext_peak fifo_peak pcontext_wait fifo_wait remote_peak bg_busy pch_busy output_busy output_physical score_physical weight_physical gamma_physical local_gamma_physical state_port_bytes memory_wait soft_wait issue_stall state_hold local_wait soft_queue_wait gamma_latency soft_exp_wait head_burst state_wait'.split()
        out={k:z[k] for k in fields}
        for key in ('T_last_local_state','T_final_output'):out[key]-=self.start
        for k in ('fifo_occupancy','pcontext_occupancy','srnu_util','bg_bus_util','pch_bus_util','bg_exp_util','bank_util'):
            out[k]=z[k]*self.now/duration
        out.update(cycles=duration,macs=w.macs,read_bytes=stats['read_bytes'],query_B=self.m['query_B'],
                query_wait=self.m['query_wait'],useful=w.macs/(duration*16*self.hw05['banks']),
                pu_busy=(z['qk']+z['pv']-self.m['query_wait'])/(duration*self.hw05['banks']),
                active_banks=sum(b.stats['macs']>0 for b in self.banks),bgs=len({b//4 for _,_,_,b,_ in self.plan.extents}),context_wait=z['context_wait'],raw=banks['raw'],
                issue_cycles=banks['issues'],local_merge_cycles=banks['smu'],softmax_beats=bg['max_cycles'],
                softmax_active=bg['max_cycles']/(4*duration),gather_read=bg['gather_rd'],gather_write=bg['gather_wr'],
                vtb_bypass=bg['vtb_bypass'],state_read=banks['state_read'],state_write=banks['state_write'],
                partial_read=banks['partial_read_bytes'],partial_write=banks['partial_write_bytes'],
                timing_stall=stats['timing_ticks']*769/2000,return_stall=stats['link_ticks']*769/2000,
                hit_rate=stats['hit']/max(1,stats['RD']),bandwidth=stats['read_bytes']/duration,
                supply_util=stats['link_ps']/(len(self.d.paths)*2000*duration),
                **{k:stats[k] for k in ('RD','ACT','PRE','REFab','WR','hit')})
        out['commands']=sum(out[k] for k in ('RD','ACT','PRE','REFab','WR'))
        return out
