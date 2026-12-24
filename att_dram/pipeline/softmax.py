"""Tagged finite-buffer Softmax. A slot holds a head through the return transfer."""
from collections import deque
from dataclasses import dataclass,field
from att_dram.microarchitecture.model import ceil


@dataclass(eq=False)
class Request:
    job: object
    head: int
    birth: int
    chunks: deque=field(default_factory=deque)
    sent: int=0
    admitted: int=-1
    slot: int=-1
    start: int=-1
    busy: bool=False


class Softmax:
    def __init__(self,s):
        self.s,self.c,self.m=s,s.c,s.stats
        self.wait=deque()
        self.q=[]
        self.slots=[None]*self.c.io_pages
        self.turn=0
        self.bus=[0,0]
        self.mx=self.sub=self.exp=self.sums=self.convert=0
        self.requests={}
        self.intervals=[]
        self.qtime=self.last=0
        self.gamma_busy=set()

    def change(self,t):
        self.m['queue_area']+=self.last*(t-self.qtime)
        self.last=len(self.q)
        self.qtime=t
        assert self.last<=self.c.queue
        self.m['queue_peak']=max(self.last,self.m['queue_peak'])

    def arrive(self,t,j,k,count):
        if self.c.disable_bg:
            return
        key=(j,k)
        if key not in self.requests:
            r=self.requests[key]=Request(j,k,t)
            self.wait.append(r)
            self.s.log(j,'SOFTMAX_REQUEST',t,0,k,valid=j.n,score_page=j.slot,weight_page=j.slot)
            self.m['requests']+=1
        r=self.requests[key]
        j.produced+=count
        if j.produced==j.r*j.n:
            self.s.life(j,'score','READY',t)
        self.s.log(j,'SCORE_READY',t,0,k,valid=count)
        r.chunks.append(count)
        self.pump(t)
        if r.slot>=0 and not r.busy:
            self.send(t,r)

    def pump(self,t):
        while True:
            while self.wait and len(self.q)<self.c.queue:
                r=self.wait.popleft()
                r.admitted=t
                self.q.append(r)
                self.change(t)
                self.m['queue_full_wait']+=t-r.birth
                self.s.log(r.job,'QUEUE_IN',t,0,r.head,depth=len(self.q))
            if not self.q or None not in self.slots:
                break
            policy=self.c.arbitration
            def priority(r):
                b=r.job.bank
                if policy=='rr':
                    return (b.id-self.turn)%len(self.s.banks)
                if policy=='ready':
                    return (b.pu is not None,-r.job.weights,r.job.seq)
                if policy=='pressure':
                    return -len(b.live)
                return r.birth
            r=min(self.q,key=priority)
            self.turn=(r.job.bank.id+1)%len(self.s.banks)
            self.q.remove(r)
            self.change(t)
            r.slot=self.slots.index(None)
            self.slots[r.slot]=r
            self.m['queue_wait']+=t-r.birth
            self.m['queue_max_wait']=max(self.m['queue_max_wait'],t-r.birth)
            self.s.log(r.job,'QUEUE_OUT',t,0,r.head,depth=len(self.q))
            self.send(t,r)

    def wire(self,t,j,k,kind,amount,reverse=False):
        index=int(self.c.duplex and reverse)
        start=max(t,self.bus[index])
        width=self.c.bus//8
        length=ceil(amount,width)
        self.bus[index]=start+length
        self.m['bus_cycles']+=length
        self.m['bus_wait']+=start-t
        self.m[kind.lower()+'_cycles']+=length
        self.m['bus_physical']+=length*width
        self.s.log(j,kind,start,length,k,payload=amount,channel=index)
        return start+length

    def send(self,t,r):
        n=r.chunks.popleft()
        j=r.job
        r.busy=True
        j.uploading+=n
        if j.uploading==j.n*j.r:
            self.s.life(j,'score','CONSUMING',t)
        a=j.bank.port(t,'score_r',4*n)
        self.m['score_bytes']+=4*n
        end=self.wire(a,j,r.head,'SCORE_TRANSFER',4*n)
        self.s.at(end,self.received,r,n)

    def received(self,t,r,n):
        r.busy=False
        r.sent+=n
        j,k=r.job,r.head
        if r.sent<j.n:
            if r.chunks:
                self.send(t,r)
            return
        assert r.sent==j.n and not r.chunks
        j.sent+=1
        if j.sent==j.r:
            self.s.life(j,'score','RELEASED',t)
        c=self.c
        start=max(t,self.mx)
        r.start=start
        beats=ceil(j.n,c.reduction)
        self.mx=start+beats
        x=max(self.mx+c.reduction_latency,self.sub)
        self.sub=x+ceil(j.n,c.sub)
        self.m['max_cycles']+=beats
        self.m['sub_cycles']+=self.sub-x
        self.s.log(j,'SOFTMAX_START',start,beats,k)
        self.s.at(self.sub+c.sub_latency,self.run_exp,r)

    def run_exp(self,t,r):
        c=self.c
        n=r.job.n
        start=max(t,self.exp)
        beats=ceil(n,c.exp)
        self.exp=start+beats*c.exp_ii
        self.m['soft_exp_wait']+=start-t
        self.m['soft_exp_ops']+=n
        self.m['exp_cycles']+=self.exp-start
        end=self.exp-c.exp_ii+c.exp_latency
        # FP16 weights are rounded before SUM, following the 00 configuration.
        begin=max(end,self.convert)
        self.convert=begin+ceil(n,c.convert)
        a=max(self.convert+c.convert_latency,self.sums)
        self.sums=a+ceil(n,c.reduction)
        self.m['sum_cycles']+=self.sums-a
        self.s.log(r.job,'EXP',start,self.exp-start,r.head,ops=n)
        self.s.at(self.sums+c.reduction_latency,self.result,r)

    def result(self,t,r):
        j,k=r.job,r.head
        self.m['soft_latency']+=t-r.start
        self.intervals.append((r.start,t))
        self.s.log(j,'SOFTMAX_COMPLETE',t,0,k)
        self.m['weight_bytes']+=j.n*2
        self.m['scalar_bytes']+=8
        self.s.at(self.wire(t,j,k,'WEIGHT_TRANSFER',j.n*2+8,True),self.writeback,r)

    def writeback(self,t,r):
        j=r.job
        done=j.bank.port(t,'weight_w',2*j.n+8)
        self.s.at(done,self.finish,r)

    def finish(self,t,r):
        j,k=r.job,r.head
        assert self.slots[r.slot] is r
        self.slots[r.slot]=None
        del self.requests[j,k]
        self.m['service']+=t-r.birth
        self.s.log(j,'WEIGHT_READY',t,0,k)
        j.scalars.add(k)
        j.weights+=1
        if j.weights==j.r:
            self.s.life(j,'weight','READY',t)
        self.pump(t)
        j.bank.wake(t)

    def gamma(self,t,j,k):
        b=j.bank.id
        assert b not in self.gamma_busy
        self.gamma_busy.add(b)
        self.m['gamma_bytes']+=2*self.c.gamma_bytes
        self.s.at(self.wire(t,j,k,'GAMMA_SEND',self.c.gamma_bytes),self.gamma_exp,j,k)

    def gamma_exp(self,t,j,k):
        start=max(t,self.exp)
        self.m['gamma_exp_wait']+=start-t
        self.exp=start+self.c.exp_ii
        self.m['exp_cycles']+=self.c.exp_ii
        self.s.log(j,'GAMMA_EXP',start,self.c.exp_ii,k)
        self.s.at(start+self.c.exp_latency,self.gamma_return,j,k)

    def gamma_return(self,t,j,k):
        done=self.wire(t,j,k,'GAMMA_RETURN',self.c.gamma_bytes,True)
        self.s.at(done,self.gamma_finish,j,k)

    def gamma_finish(self,t,j,k):
        self.gamma_busy.remove(j.bank.id)
        j.bank.gamma_done(t,j,k)
