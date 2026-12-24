"""Global time in PU cycles. DRAM timestamps stay in integer ps / tCK."""
from collections import deque
from dataclasses import replace
from functools import lru_cache
from att_dram.memory.timing import DRAM
from att_dram.memory.joint import order
from att_dram.microarchitecture.model import Mode,ceil
from att_dram.microarchitecture.simulator import Phase


class Fabric(DRAM):
    """One PCH command stream. Optional private return paths still share CAS timing."""
    def __init__(self,m,c,trace):
        super().__init__(dict(m,link=c.link),trace)
        self.private=c.scope=='bank'
        self.links=[0]*m['banks']

    def transact(self,b,*args,**kwargs):
        if not self.private:
            return super().transact(b,*args,**kwargs)
        self.link=self.links[b]
        self.links[b]=t=super().transact(b,*args,**kwargs)
        self.link=max(self.links)
        self.inflight=deque(sorted(self.inflight))
        return t


class Transfer:
    """Bounded arbitration quantum. Only the next quantum can reserve commands."""
    def __init__(self,sim,t,kind,requests,callback):
        self.s,self.kind,self.reqs,self.complete=sim,kind,requests,callback
        self.answers={}
        self.pos=0
        sim.at(t,self.step)

    def step(self,t):
        d=self.s.d
        n=self.s.c.quantum
        batch=self.reqs[self.pos:self.pos+n]
        d.label=self.kind
        self.answers.update(d.submit(batch,t*d.pu))
        self.pos+=len(batch)
        if self.pos<len(self.reqs):
            self.s.at(max(t,ceil((d.cmd-1)*d.ck,d.pu)),self.step)
        else:
            self.complete(t,self.answers)


@lru_cache(maxsize=128)
def sequence(h,r,n,kind):
    # The immutable phase sequencer defines every tag; arrival times are never cached.
    return order(h,Mode('temporal',r),r,n,kind)


class Engine(Phase):
    """Specialization for 16 FP16 lanes, one word/dot step and one temporal batch.
    Suspend at each request window. Reuse Phase.issue for all MAC/port/RAW events.
    """
    def __init__(self,j,kind,t):
        self.j,self.b,self.sim=j,j.bank,j.bank.sim
        self.c,self.a=self.sim.c,j.layout
        self.origin=t
        h=self.sim.hw
        super().__init__(h,Mode('temporal',j.r),j.r,(True,)*j.n,kind)
        assert h.lanes==h.word//2==h.tile==16 and h.partials==1
        self.pv=kind=='pv'
        self.gather=self.pv and self.a.token
        self.tags=sequence(h,j.r,j.n,kind)
        self.context_ready=self.ingress.book(0,j.r*(h.block if self.pv else h.dim)*2)-1+h.access
        self.dot_slot={x:x%h.dots for x in range(max(h.dim,h.block))}
        self.promoted=[]
        self.free=[0]*h.latch
        self.local=self.a.shard(j.i*h.block)[1]
        self.window=(self.c.gather//self.c.pages//h.word if self.gather else h.prefetch)
        self.staged=[]
        self.count=0
        self.zero=t
        self.wait_gather=0
        self.vtb_free=t
        self.pending=self.sim.pending[j.stream] if self.pv else ()
        self.last_time=t
        self.starts=[0]*j.r
        self.trace=self.sim.detail
        self.trace_mac=self.sim.debug

    def start(self,t):
        if self.gather and self.j.early:
            self.j.consumer=self
            if self.j.first is not None:
                self.deliver(t,*self.j.first)
        else:
            self.enqueue(t,0)

    def emit(self,kind,at,duration,tag,word=''):
        if kind=='mac' and self.trace_mac:
            self.sim.log(self.j,self.phase.upper()+'_ISSUE',self.origin+at,duration,tag[-1][0],row=tag[2])
        if kind not in ('score_write','output_write'):
            return
        _,_,row,_,heads=tag
        j=self.j
        k=heads[0]
        done=self.origin+at+duration-1+self.h.access
        if self.pv:
            if row==self.h.dim-1:
                self.sim.at(done,self.b.output,j,k)
        else:
            self.starts[k]+=1
            chunk=self.c.chunk if self.c.arrival=='stream' else j.n
            if self.c.arrival!='block' and (self.starts[k]%chunk==0 or self.starts[k]==j.n):
                amount=(self.starts[k]-1)%chunk+1
                self.sim.at(done,self.sim.bg.arrive,j,k,amount)

    def enqueue(self,t,i,early=False):
        a,b=self.a,self.b.id
        pv=self.pv
        stop=min(len(self.tags),i+self.window)
        if self.gather:
            page=(i//self.window)%self.c.pages
            t=max(t,self.b.pages[page])
            self.sim.log(self.j,'GATHER_FILL',t,0,page=page)
        else:
            page=-1
        keys={}
        deps=[]
        for (_,tile,row,off),cnt in self.tags[i:stop]:
            local=self.local+tile*self.h.tile+off
            if not pv:
                spans=[a.offset(False,self.local+row,off)]
                missing=0
            elif self.gather:
                spans=[a.offset(True,x,row)//a.burst*a.burst for x in range(local,local+cnt)]
                missing=0
            else:
                missing=sum((b,u) in self.pending for u in range(local,local+cnt)) if self.pending else 0
                spans=[] if missing==cnt else [a.offset(True,local,row)]
            for x in spans:
                assert x%a.burst==0
                keys[b,x,False]=None
            deps.append((spans,2*missing))
        requests=[(*k,None) for k in keys]
        if self.gather:
            requests.sort()
            assert sum(2*cnt for tag,cnt in self.tags[i:stop])<=self.c.gather//self.c.pages
        def returned(now,answer):
            sim=self.sim
            if self.gather:
                w=self.b.gw
                for ps in sorted(answer.values()):
                    w=max(w,ceil(ps,sim.d.pu))+ceil(a.burst,sim.d.m['local_width'])
                self.b.gw=w
                if self.c.gather_ports==1:
                    self.b.gr=w
                sim.stats['gather_wr']+=len(answer)*a.burst
                sim.stats['gather_wcycles']+=len(answer)*ceil(a.burst,sim.d.m['local_width'])
                sim.log(self.j,'GATHER_READY',w,0,page=page)
                ready=[w]*(stop-i)
                if early:
                    self.j.first=(i,ready,page)
                    if self.j.consumer:
                        self.j.consumer.deliver(now,i,ready,page)
                    return
            else:
                ready=[]
                for offsets,by in deps:
                    end=ceil(answer[b,offsets[0],False],sim.d.pu) if offsets else t
                    if by:
                        self.vtb_free=max(self.vtb_free,t)+ceil(by,sim.d.m['vtb_width'])
                        end=max(end,self.vtb_free+sim.d.m['local_latency'])
                        sim.stats['vtb_bypass']+=by
                        end=max(end,self.zero)+1
                        self.zero=end
                    ready.append(end)
            self.deliver(now,i,ready,page)
        Transfer(self.sim,t,'gather' if self.gather else self.phase,requests,returned)

    def deliver(self,now,i,times,page):
        h,b,j=self.h,self.b,self.j
        assert i==len(self.promoted)
        first=None
        for k,available in enumerate(times,i):
            if self.gather:
                credit=self.promoted[k-h.prefetch]+self.origin if k>=h.prefetch else self.origin
                start=max(credit,b.gr,available)
                self.sim.stats['gather_backpressure']+=max(0,credit-max(b.gr,available))
                if first is None:
                    first=start
                b.gr=start+ceil(h.word,self.sim.d.m['local_width'])
                available=b.gr+self.sim.d.m['local_latency']
                self.sim.stats['gather_rd']+=h.word
                self.sim.stats['gather_rcycles']+=ceil(h.word,self.sim.d.m['local_width'])
            slot=k%h.latch
            ready=max(available-self.origin,self.free[slot],self.promoted[-1]+1 if k else 0)
            self.promoted.append(ready)
            if self.sim.debug:
                self.sim.log(j,'WORD_READY',self.origin+ready,1,word=k,stage=self.phase)
            (_,tile,row,off),cnt=self.tags[k]
            self.staged.append((tile,row,off,cnt,ready,slot))
            # End of a latch wave or of the current group of independent dots.
            if len(self.staged)==h.latch or row%h.dots==h.dots-1 or row==(h.dim if self.pv else j.n)-1:
                for ti,x,o,n,r,sl in self.staged:
                    last=self.pv or o+n==h.dim
                    final=not self.pv or (ti+1)*h.tile>=j.n
                    for head in range(j.r):
                        mac=self.issue(x,ti,o//h.lanes,ti*h.tile+o,range(n),(head,),r,0,last,final)
                    self.free[sl]=mac+1
                self.staged.clear()
        stop=i+len(times)
        if self.gather:
            self.sim.log(j,'GATHER_READ',first,b.gr-first,page=page)
            if self.c.gather_ports==1:
                b.gw=b.gr
            b.pages[page]=b.gr
            self.sim.log(j,'GATHER_RELEASE',b.gr,0,page=page)
        if stop<len(self.tags):
            if self.gather:
                when=max(now,b.pages[(stop//self.window)%self.c.pages])
                if self.c.fetch=='none':
                    when=max(when,b.gr)
            else:
                end=min(len(self.tags),stop+self.window)
                when=max(now,self.origin+self.promoted[end-h.prefetch-1])
            self.sim.at(when,self.enqueue,stop)
        else:
            assert not self.staged and self.end>=self.t and self.s['macs']==j.r*j.n*h.dim
            self.wait(self.end,'drain',())
            self.sim.at(self.origin+self.t,b.finish,j,self.phase,self.s)
