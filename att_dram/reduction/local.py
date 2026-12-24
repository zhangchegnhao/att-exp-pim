"""Adapt the 03 ACG without changing its QK/PV engine or DRAM controller."""
from collections import Counter
from types import SimpleNamespace
from att_dram.pipeline.acg import ACG
from att_dram.pipeline.bank import Bank,Job
from att_dram.pipeline.softmax import Softmax
from att_dram.memory.layout import Layout
from att_dram.microarchitecture.model import ceil
from .network import RoutedSoftmax


class LocalBank(Bank):
    def __init__(self,sim,bid):
        super().__init__(sim,bid)
        self.owned=set()
        self.remote_busy=False
        self.borrowed=False
        self.remote_queue=[]
        self.last_job={}
        self.timing=[]
        self.scheduled=set()

    def wake(self,t):
        if t not in self.scheduled:
            self.scheduled.add(t)
            self.sim.at(t,self.sim.dispatch)

    def launch(self,t,kind,j):
        if kind=='qk' and not j.index:
            for k in range(j.r):
                self.sim.log(j,'PRODUCING',t,0,k,version=0)
        super().launch(t,kind,j)

    def commit(self,t,j,k):
        super().commit(t,j,k)
        p=self.sim.host
        if j is self.last_job[j.stream,j.base]:
            key=(j.stream,(j.base+k)%self.c.active)
            assert key not in self.owned
            self.owned.add(key)
            def release(now):
                self.owned.remove(key)
                self.wake(now)
            p.leaf(t,self.id,j.stream,j.base+k,j.index+1,release)

    def finish(self,t,j,kind,stats):
        self.timing.append((self.pu[2],t,kind))
        super().finish(t,j,kind,stats)

    def next_task(self,t):
        if self.remote_busy and self.c.arch=='A':
            if self.qcount<len(self.plan) or self.live:
                self.switch(t,'remote_issue')
            else:
                self.switch(t,'idle')
            return
        todo=super().next_task(t)
        if todo and todo[0]=='qk':
            j=todo[1]
            if j.release>t:
                self.switch(t,'not_arrived')
                return
            if self.borrowed:
                self.switch(t,'page_wait')
                return
            if not j.index and any((j.stream,k) in self.owned for k in range(j.r)):
                self.switch(t,'state_hold')
                return
        return todo

    def merge(self,t):
        if not self.remote_busy:
            super().merge(t)

    def try_remote(self,t,early):
        if not self.remote_queue or self.remote_busy or self.smu or (self.pu and self.c.arch=='A'):
            return
        c=self.c
        wanted=c.priority=='reduce' or (c.priority=='pressure' and
                   (len(self.sim.host.remote[self.id].held)>=c.remote or
                    self.reason=='state_hold' or self.borrowed))
        if early!=bool(wanted):
            return
        task=self.remote_queue.pop(0)
        self.remote_busy=True
        task(t)


class Group:
    life=ACG.life
    def __init__(self,p,g):
        self.host,self.g,self.c,self.hw=p,g,p.c,p.hw
        self.stats=Counter()
        self.d=p.d
        self.debug=self.detail=p.trace
        self.at=p.at
        self.layouts_banks=range(4)
        self.banks=[LocalBank(self,4*g+b) for b in range(4)]
        self.bg=(Softmax if p.legacy else RoutedSoftmax)(self)
        self.pending=[set() for _ in range(self.c.streams)]
        self.maps=[]
        self.iteration=0

    def log(self,j,event,t,duration,head=-1,**kw):
        if self.host.trace:
            if 'state' in kw:
                kw['page_state']=kw.pop('state')
            self.host.emit(t,event,None,duration=duration,src=j.bank.id,request=j.stream,
                           head=j.base+head if head>=0 else -1,layer=self.c.layer,kv=self.c.kv+j.base//self.c.group,block=j.global_block,context=j.slot,batch=j.base,bg=self.g,**kw)

    def dispatch(self,t):
        for b in self.banks:
            b.scheduled.discard(t)
            if not b.plan and not b.remote_queue:
                continue
            b.try_remote(t,True)
            b.prepare(t)
            b.merge(t)
            todo=b.next_task(t)
            if todo:
                b.launch(t,*todo)
            b.try_remote(t,False)
            if b.remote_busy and b.c.arch=='A':
                assert not b.pu
                b.switch(t,'remote_issue' if b.qcount<len(b.plan) or b.live else 'idle')
        if self.host.page_waiters:
            self.host.page_pump(t)

    def plan(self):
        p,c=self.host,self.c
        maxblocks=max((len(p.shards.get((stream,b.id),[])) for stream in range(c.streams)
                       for b in self.banks),default=0)
        if not maxblocks:
            return
        self.maps=[Layout(c.layout,self.hw.dim,c.block,self.hw.tile,maxblocks*4*c.block,
                          self.hw.word,p.spec['memory'],stream=k,domain=c.streams*c.kv_groups) for k in range(c.streams*c.kv_groups)]
        for b in self.banks:
            jobs=[]
            for stream in range(c.streams):
                for base in range(0,p.heads,min(c.active,c.group)):
                    layout=self.maps[stream*c.kv_groups+base//c.group]
                    for i,(idx,n) in enumerate(p.shards.get((stream,b.id),[])):
                        j=Job(b,0,layout,i*4+b.id%4,n,base,min(c.active,c.group))
                        j.stream=stream
                        j.global_block=idx
                        j.release=stream*c.gap
                        jobs.append(j)
                        b.last_job[stream,base]=j
            if c.pattern!='serial':
                jobs.sort(key=lambda j:(j.base,j.index,j.stream))
            for i,j in enumerate(jobs):
                j.seq=i
            b.plan=jobs
        for k in range(c.streams if c.gap else 1):
            p.at(k*c.gap,self.dispatch)
