"""Verification uses one bit per token. Physical state tags use bounded fields."""
from dataclasses import dataclass,replace
from collections import deque

@dataclass(frozen=True)
class StateDescriptor:
    request:int
    layer:int
    head:int
    kv:int
    die:int
    pch:int
    bg:int
    bank:int
    shard:int
    version:int
    valid:bool
    coverage:int
    address:int
    destination:int

    @property
    def key(self):
        return self.request,self.layer,self.head,self.kv

    def __post_init__(self):
        if self.valid!=bool(self.coverage) or self.version<0:
            raise ValueError('invalid descriptor')

    def join(self,other):
        if self.key!=other.key or self.coverage & other.coverage:
            raise ValueError('identity or coverage violation')
        if not self.valid:
            return other
        if not other.valid:
            return self
        return replace(self,version=max(self.version,other.version)+1,
                       coverage=self.coverage|other.coverage,shard=self.shard|other.shard)


@dataclass(eq=False)
class State:
    desc:StateDescriptor
    node:int
    time:int
    release:object
    depth:int=0
    live:bool=True
    data:object=None

    def free(self,sim,t):
        assert self.live and t>=self.time
        self.live=False
        sim.emit(t,'STATE_RELEASE',self)
        self.release(t)


class Credits:
    """FIFO credit waiters retain upstream ownership. No unbounded payload queue."""
    def __init__(self,s,n,name):
        self.s,self.n,self.name=s,n,name
        self.free=list(range(n))
        self.wait=deque()
        self.held={}
        self.peak=0
        self.area=0

    def get(self,t,fn):
        assert self.n>0
        self.wait.append((t,fn))
        self.pump(t)

    def pump(self,t):
        while self.free and self.wait:
            birth,fn=self.wait.popleft()
            slot=self.free.pop(0)
            self.held[slot]=t
            self.s.emit(t,'CREDIT_ALLOCATE',pool=self.name,pool_id=self.index,slot=slot,wait=t-birth)
            self.s.m[self.name+'_wait']+=t-birth
            self.peak=max(self.peak,len(self.held))
            assert len(self.held)<=self.n
            self.s.at(t,fn,slot)

    def put(self,t,slot):
        self.s.emit(t,'CREDIT_FREE',pool=self.name,pool_id=self.index,slot=slot)
        self.area+=t-self.held.pop(slot)
        self.free.append(slot)
        self.pump(t)
