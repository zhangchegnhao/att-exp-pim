"""Mapped execution reuses 01 issue, 02 addresses, 03 Bank and 04 reduction events."""
from collections import Counter,defaultdict
from dataclasses import replace
from heapq import heappop
from copy import copy
from att_dram.microarchitecture.model import Port,ceil
from att_dram.pipeline.bank import Bank,Job
from att_dram.pipeline.memory import Engine
from att_dram.reduction.local import LocalBank,Group
from att_dram.reduction.model import Model
from att_dram.reduction.state import StateDescriptor,State
from att_dram.reduction.stats import summarize
from .placement import index,deploy
from .supply import Supply


class MappedBank(LocalBank):
    def commit(self,t,j,k):
        Bank.commit(self,t,j,k)
        if j is not self.last_job[j.stream,j.base]:
            return
        # The slot is batch-relative even when G is not divisible by R.
        slot=(j.stream,k)
        assert slot not in self.owned
        self.owned.add(slot)
        def release(now):
            self.owned.remove(slot)
            self.wake(now)
        self.sim.host.ready(t,self.id,j,k,release)

    def launch(self,t,kind,j):
        s=self.sim
        assert not self.pu and self.c.arch=='A' and not self.remote_busy
        self.pu=(kind,j,t)
        self.switch(t,kind)
        if kind=='qk':
            assert not self.live
            self.occupancy(t)
            j.slot=self.free.pop(0)
            self.live.append(j)
            self.occupancy(t)
            self.qcount+=1
            self.starts.append(t)
            j.start=t
            for page in ('score','weight','output'):
                s.life(j,page,'ALLOCATED',t)
            for page in ('score','weight'):
                s.life(j,page,'PRODUCING',t)
        else:
            assert j.qdone and j.weights==j.r and not j.pstarted
            self.pcount+=1
            j.pstarted=True
            s.life(j,'weight','CONSUMING',t)
            s.life(j,'output','PRODUCING',t)
            buf=s.host.vtb
            s.pending[j.stream]=buf.pending(j.layout) if buf else ()
        s.log(j,kind.upper()+'_START',t,0)
        if not j.r&(j.r-1):
            unit=Engine(j,kind,t)
        else:
            # Operand word order is independent of the number of active visits.
            # Size the latch scoreboard at physical width and issue only live heads.
            proxy=copy(j)
            proxy.r=self.c.active
            unit=Engine(proxy,kind,t)
            unit.j=j
            unit.g=j.r
            unit.ingress=Port(s.hw.rf_load,s.hw.ideal_ports)
            unit.context_ready=unit.ingress.book(0,j.r*(s.hw.block if unit.pv else s.hw.dim)*2)-1+s.hw.access
        unit.start(t)


class Execution(Model):
    def __init__(self,s,w,p,hw,baseline=False,trace=False,values=None,dram=None,origin=0,vtb=None):
        self.w,self.plan,self.hw05=w,p,hw
        self.start=origin
        self.vtb=vtb
        self.pages=index(w,p)
        self.cover={}
        self.routes={}
        self.count=0
        self.next_head=Counter()
        self.pending_fold=defaultdict(list)
        opt={k:hw[k] for k in ('link','slots','gather','fifo','pcontexts','remote','pch')}
        opt.update(arch='A',group=p.mode,kv_groups=w.hkv,active=p.mode,length=w.length,
                   layer=w.layer,streams=w.batch,layout=p.layout,design=p.design,baseline=baseline)
        super().__init__(dict(s,pu=dict(s['pu'],dim=w.dim)),opt,trace=trace,values=values)
        self.d=dram or Supply(s,hw,[] if trace else None)
        self.before=self.d.stats.copy()
        self.before_bytes=self.d.loads.copy()
        self.before_vtb=vtb.stats.copy() if vtb else Counter()
        for group in self.groups:
            group.d=self.d
            group.banks=[MappedBank(group,4*group.g+i) for i in range(4)]
        self.banks=[b for g in self.groups for b in g.banks]
        self.now=origin

    def build(self,key):
        super().build(key)
        if self.w.hkv==1:return
        # A later KV group may have all its banks free while a prior group
        # needs one of its banks. Open PCH contexts in head order per request.
        # Payload remains in its owned upstream slot until actually transferred.
        fold=self.upper[key]
        submit=fold.arrive
        req,_,head,_=key
        def ordered(t,x):
            if head<self.next_head[req]:
                submit(t,x)
                return
            self.pending_fold[req,head].append((submit,x))
            while (req,self.next_head[req]) in self.pending_fold:
                items=self.pending_fold.pop((req,self.next_head[req]))
                self.next_head[req]+=1
                for start,y in items:start(t,y)
        fold.arrive=ordered

    def assign(self):
        w=self.w
        self.heads=w.hq
        self.c.group=w.g
        self.c.length=sum(w.sizes)/w.batch
        for (r,j,b),pages in self.pages.items():
            mask=0
            for a in pages:
                start=a.global_block*32
                n=min(32,w.sizes[r]-start)
                mask|=((1<<n)-1)<<start
            self.cover[r,j,b]=mask
        for r,L in enumerate(w.sizes):
            for j in range(w.hkv):
                ids=[b for b in range(16) if (r,j,b) in self.pages]
                self.routes[r,j]=ids
                self.participants[r]=ids
                self.count+=len(ids)*w.g
                assert sum(self.cover[r,j,b].bit_count() for b in ids)==L
                for h in range(j*w.g,(j+1)*w.g):
                    key=(r,w.layer,h,j)
                    self.expected[key]=(1<<L)-1
                    self.build(key)
        self.participants={r:sorted(set(b for j in range(w.hkv) for b in self.routes[r,j])) for r in range(w.batch)}

    def ready(self,t,b,j,k,release):
        r,h,kv=j.stream,j.base+k,j.layout.kv
        key=(r,self.w.layer,h,kv)
        assert (key,b) not in self.local and h//self.w.g==kv
        self.local[key,b]=t
        d=StateDescriptor(*key,0,0,b//4,b%4,1<<b,j.index+1,True,self.cover[r,kv,b],
                          (r*self.c.active+k)*self.size,-1)
        def retire(now):
            self.m['residency']+=now-t
            self.m['max_residency']=max(self.m['max_residency'],now-t)
            release(now)
        x=State(d,b,t,retire,data=None if self.values is None else self.values[r,b,h])
        self.emit(t,'LOCAL_STATE_READY',x,src=b)
        self.emit(t,'STATE_DESCRIPTOR_READY',x,src=b)
        if self.c.baseline:
            x.free(self,t)
        else:
            self.submit_leaf(t,x)

    def dispatch_plan(self):
        w,p=self.w,self.plan
        # The BG return-domain rotation staggers requests across independent groups.
        # In pressure mode, finish a finite wave before admitting another wave.
        for b in self.banks:
            jobs=[]
            for (r,j,bid),pages in self.pages.items():
                if b.id!=bid:continue
                for base in range(0,w.g,p.mode):
                    for i,page in enumerate(pages):
                        n=min(32,w.sizes[r]-page.global_block*32)
                        job=Job(b,0,page,i*4+bid%4,n,j*w.g+base,min(p.mode,w.g-base))
                        job.global_block=page.global_block
                        job.stream=r
                        job.release=self.start+w.times[r]
                        jobs.append(job)
                        b.last_job[r,job.base]=job
            def priority(job):
                r=job.stream
                # Order only within an admission cohort. Later arrivals cannot
                # reorder earlier descriptors or reserve their resources.
                common=(job.release,)
                orders={'fifo':(r,job.base,job.index),'rr':(job.base,r,job.index),
                     'interleaved':(job.base,job.index,r),'balanced':(w.sizes[r],r,job.base,job.index),
                     'supply':(job.base,job.index,(r-b.id//4)%w.batch),
                     'pressure':(r//self.c.pcontexts,job.base,job.index,r)}
                return common+orders[p.schedule]
            jobs.sort(key=priority)
            for i,j in enumerate(jobs):j.seq=i
            b.plan=jobs
        for g in self.groups:
            for t in sorted(set(w.times)):
                self.at(self.start+t,g.dispatch)

    def run(self):
        self.dispatch_plan()
        while self.events:
            t,_,fn,args=heappop(self.events)
            self.now=t
            fn(t,*args)
        for b in self.banks:
            b.switch(self.now,'idle')
            assert b.finished==len(b.plan) and not (b.live or b.owned or b.remote_queue or b.remote_busy),(
                self.plan.info(),b.id,b.finished,len(b.plan),b.owned)
        assert not self.pending_fold and len(self.local)==self.count and all(not q.held and not q.wait for q in self.pools())
        assert all(not g.bg.requests for g in self.groups)
        if self.c.baseline:return max(self.local.values())-self.start
        assert set(self.final)==set(self.expected) and self.now==max(self.final.values())
        assert self.m['bg_merges']+self.m['pch_merges']==self.count-len(self.final)
        assert self.m['cross_exp']+self.m['empty_bypass']==self.count-len(self.final)
        z=summarize(self)
        elapsed=self.now-self.start
        w=self.w
        assert z['macs']==w.macs
        stats=self.d.stats-self.before
        times=[max(t for k,t in self.final.items() if k[0]==r) for r in range(w.batch)]
        self.requests=[dict(request=w.request+r,arrival=w.times[r],length=w.sizes[r],
            first=min(j.start for b in self.banks for j in b.plan if j.stream==r)-self.start,
            completion=t-self.start,latency=t-self.start-w.times[r]) for r,t in enumerate(times)]
        inv=[1/x['latency'] for x in self.requests]
        self.loads=[]
        for b in self.banks[:self.hw05['banks']]:
            self.loads.append(dict(bank=b.id,bg=b.id//4,macs=b.stats['macs'],
                read_B=self.d.loads[b.id]-self.before_bytes[b.id],
                pu_busy=(b.stats['qk']+b.stats['pv'])/elapsed,raw=b.stats['raw'],
                issue_stall=b.stats['remote_issue'],memory=b.stats['memory']+b.stats['fill']))
        z.update(cycles=elapsed,throughput=w.batch/elapsed,fairness=sum(inv)**2/(len(inv)*sum(x*x for x in inv)),
            max_wait=max(x['first']-x['arrival'] for x in self.requests),
            mean_latency=sum(x['latency'] for x in self.requests)/w.batch,
            useful=w.macs/(elapsed*16*self.hw05['banks']),pu_busy=(z['qk']+z['pv'])/(elapsed*self.hw05['banks']),
            raw_stall=sum(x['raw'] for x in self.loads),imbalance=max(x['macs'] for x in self.loads)*len(self.loads)/w.macs,
            active_banks=sum(x['macs']>0 for x in self.loads),
            effective_banks=self.count/len(self.final),read_bytes=stats['read_bytes'],
            consumed_bw=stats['read_bytes']/elapsed,logical_reads=w.logical*ceil(w.g,self.plan.mode),
            reuse=w.macs/max(1,stats['read_bytes']//2),batch_eff=w.g/(ceil(w.g,self.plan.mode)*self.plan.mode),
            commands=sum(stats[k] for k in ('RD','WR','ACT','PRE','REFab')),
            timing_stall=stats['timing_ticks']*self.d.ck/self.d.pu,return_stall=stats['link_ticks']*self.d.ck/self.d.pu,
            reduction_ops=z['bank_ops']+z['pch_ops'],gather_B=sum(g.stats['gather_wr'] for g in self.groups),
            vtb_bypass=sum(g.stats['vtb_bypass'] for g in self.groups),
            **{k:stats[k] for k in ('RD','ACT','PRE','REFab','WR')})
        return z
