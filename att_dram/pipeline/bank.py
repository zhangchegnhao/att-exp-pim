"""Per-bank scoreboard for the PU, page ownership and ordered FP32 state updates."""
from collections import Counter,defaultdict
from att_dram.microarchitecture.model import ceil,STALLS
from .memory import Engine


class Job:
    def __init__(self,bank,seq,layout,i,n,base,r):
        self.bank,self.seq,self.layout=bank,seq,layout
        self.i,self.n,self.base,self.r=i,n,base,r
        self.stream=layout.stream
        self.index=i//len(bank.sim.layouts_banks)
        self.slot=-1
        self.sent=self.weights=self.produced=self.uploading=0
        self.qdone=self.pstarted=self.pdone=False
        self.early=False
        self.first=self.consumer=None
        self.scalars=set()
        self.out={}
        self.gamma={}
        self.merged=set()
        self.life={}

    def key(self,k):
        return self.stream,self.base+k


class Bank:
    def __init__(self,sim,bid):
        self.sim,self.id,self.c=sim,bid,sim.c
        self.reset(0)

    def reset(self,t):
        self.plan=[]
        self.live=[]
        self.free=list(range(self.c.contexts))
        self.pages=[t]*self.c.pages
        self.gw=self.gr=t
        self.completed=defaultdict(int)
        self.resources=defaultdict(int)
        self.pu=self.smu=self.preparing=None
        self.qcount=self.pcount=self.finished=0
        self.flush=False
        self.waiting=None
        self.prefetching=None
        self.reason='idle'
        self.since=t
        self.end=t
        self.begin=t
        self.first=0
        self.starts=[]
        self.pu_ranges=[]
        self.merge_ranges=[]
        self.stats=Counter()
        self.peak=self.occupied=0
        self.hold=t
        self.wakeup=-1

    def port(self,t,name,size):
        start=max(t,self.resources[name])
        width=self.c.state_width if name.startswith('state') else self.c.context_width
        stop=start+ceil(size,width)
        self.stats['port_write' if name.endswith('_w') else 'port_read']+=start-t
        self.resources[name]=stop
        return stop+self.c.port_latency

    def wake(self,t):
        if self.wakeup!=t:
            self.wakeup=t
            self.sim.at(t,self.sim.dispatch)

    def switch(self,t,reason):
        assert t>=self.since
        self.stats[self.reason]+=t-self.since
        self.reason,self.since=reason,t

    def occupancy(self,t):
        self.occupied+=len(self.live)*(t-self.hold)
        self.hold=t
        self.peak=max(self.peak,len(self.live))
        assert len(self.live)+len(self.free)==self.c.contexts

    def next_task(self,t):
        if self.pu:
            return None
        if self.smu and (self.c.arch in 'AB' or self.c.output_ports==1 and self.can_pv()):
            self.switch(t,'merge_blocked' if self.c.arch in 'AB' else 'output_conflict')
            return None
        if self.finished==len(self.plan):
            self.switch(t,'idle')
            return None
        if self.c.arch in 'AC' and self.live:
            choose=False
        else:
            choose=self.qcount<len(self.plan) and bool(self.free)
        if choose and self.live and self.plan[self.qcount].base!=self.live[0].base:
            choose=False
        first=next((j for j in self.live if not j.pstarted),None)
        pair=(self.c.schedule=='fixed' and self.c.contexts>1 and self.c.arch in 'BD')
        if pair and self.qcount%2==0 and first and first.seq//2<self.qcount//2:
            choose=False
        if pair and self.qcount%2 and self.pcount<self.qcount-1:
            choose=False
        if choose and (pair or not self.can_pv() or self.c.schedule=='fill'):
            return 'qk',self.plan[self.qcount]
        if first and self.can_pv():
            return 'pv',first
        if first and self.flush:
            why='vtb_wait'
        elif first and first.weights<first.r:
            why='queue_stall' if any(r.job is first for r in self.sim.bg.wait) else 'soft_wait'
        elif len(self.live)>=self.c.contexts and self.qcount<len(self.plan):
            why='context_full'
        else:
            why='state_wait'
        self.switch(t,why)
        return None

    def can_pv(self):
        j=next((j for j in self.live if not j.pstarted),None)
        return bool(j and j.qdone and j.weights==j.r and not self.flush)

    def launch(self,t,kind,j):
        s=self.sim
        assert not self.pu
        self.pu=(kind,j,t)
        self.switch(t,kind)
        if kind=='qk':
            self.occupancy(t)
            j.slot=self.free.pop(0)
            assert all(x.slot!=j.slot for x in self.live)
            self.live.append(j)
            self.occupancy(t)
            self.qcount+=1
            self.starts.append(t)
            j.start=t
            for p in ('score','weight','output'):
                s.life(j,p,'ALLOCATED',t)
            s.life(j,'score','PRODUCING',t)
            s.life(j,'weight','PRODUCING',t)
            if self.c.layout=='E' and self.c.fetch=='early' and self.prefetching is None:
                j.early=True
                self.prefetching=j
        else:
            assert j.weights==j.r and j.qdone and not j.pstarted
            self.pcount+=1
            j.pstarted=True
            s.life(j,'weight','CONSUMING',t)
            s.life(j,'output','PRODUCING',t)
        s.log(j,kind.upper()+'_START',t,0)
        if self.c.ideal:
            if kind=='pv':
                s.at(t+256,self.output,j,0)
            s.at(t+256,self.finish,j,kind,Counter(issues=256,macs=4096))
        else:
            Engine(j,kind,t).start(t)
            if kind=='qk' and j.early:
                Engine(j,'pv',t).enqueue(t,0,True)
                self.stats['early_pages']+=1

    def finish(self,t,j,kind,stats):
        s=self.sim
        k,task,start=self.pu
        assert k==kind and j is task
        self.pu=None
        self.pu_ranges.append((start,t))
        s.log(j,kind.upper()+'_COMPLETE',t,0)
        s.log(j,kind.upper(),start,t-start)
        assert sum(stats[x] for x in STALLS)+stats['issues']==t-start
        for key in ('issues','macs','partial_read_bytes','partial_write_bytes',*STALLS):
            self.stats[key]+=stats[key]
        if kind=='pv' and self.c.layout=='E':
            self.stats['gather_wait']+=stats['memory']+stats['fill']
        if kind=='qk':
            j.qdone=True
            if self.c.disable_bg:
                j.weights=j.r
                j.scalars=set(range(j.r))
                s.life(j,'score','RELEASED',t)
                s.life(j,'weight','READY',t)
            elif self.c.ideal:
                a=max(t,s.ideal_end)
                s.ideal_end=a+32
                s.log(j,'SOFTMAX_START',a,32,0)
                s.at(s.ideal_end,self.ideal_done,j)
            elif self.c.arrival=='block':
                for h in range(j.r):
                    s.bg.arrive(t,j,h,j.n)
        else:
            j.pdone=True
            if j.early:
                assert self.prefetching is j
                self.prefetching=None
                nxt=next((x for x in self.live if not x.pstarted),None)
                if nxt:
                    self.prefetching=nxt
                    nxt.early=True
                    Engine(nxt,'pv',t).enqueue(t,0,True)
                    self.stats['early_pages']+=1
            s.life(j,'weight','RELEASED',t)
            s.life(j,'output','READY',t)
            if j.merged or (self.smu and self.smu[0] is j):
                s.life(j,'output','CONSUMING',t)
            assert len(j.out)==j.r
        self.wake(t)

    def ideal_done(self,t,j):
        j.weights=1
        j.scalars.add(0)
        self.sim.life(j,'score','RELEASED',t)
        self.sim.life(j,'weight','READY',t)
        self.wake(t)

    def output(self,t,j,k):
        assert k not in j.out
        j.out[k]=t
        self.sim.log(j,'OUTPUT_READY',t,0,k)
        self.wake(t)

    def gamma_done(self,t,j,k):
        assert self.preparing==(j,k) and self.completed[j.key(k)]==j.index
        self.preparing=None
        self.stats['gamma_latency']+=t-j.gamma[k]
        j.gamma[k]=t
        self.sim.log(j,'GAMMA_READY',t,0,k,version=j.index)
        self.wake(t)

    def prepare(self,t):
        if self.preparing:
            return
        s,c=self.sim,self.c
        for j in self.live:
            if not j.index:
                continue
            for k in range(j.r):
                if (k not in j.scalars or k in j.gamma or self.completed[j.key(k)]!=j.index
                        or (c.gamma!='early' and k not in j.out)):
                    continue
                self.preparing=(j,k)
                j.gamma[k]=t
                self.stats['gamma_ops']+=1
                s.log(j,'GAMMA_REQUEST',t,0,k,version=j.index)
                # Running m and block m are read before comparing.
                a=self.port(t,'state_r',4)+c.compare
                self.stats['state_read']+=8
                if c.gamma=='local':
                    s.at(a+c.exp_latency,self.gamma_done,j,k)
                else:
                    s.at(a,s.bg.gamma,j,k)
                return

    def merge(self,t):
        if self.smu or (self.pu and (self.c.arch in 'AB' or
                                     self.c.output_ports==1 and self.pu[0]=='pv')):
            return
        s,c=self.sim,self.c
        for j in self.live:
            for k,ready in j.out.items():
                if k in j.merged or self.completed[j.key(k)]!=j.index:
                    continue
                if j.index and (k not in j.gamma or self.preparing==(j,k)):
                    continue
                self.smu=(j,k)
                if j.life['output']=='READY':
                    s.life(j,'output','CONSUMING',t)
                if c.arch in 'AB':
                    self.switch(t,'merge_blocked')
                size=4*(s.hw.dim+2)
                self.stats['smu_wait']+=t-ready
                self.stats['dependency']+=max(0,self.resources.get(j.key(k),0)-ready)
                self.stats['state_write']+=size
                self.stats['state_read']+=size
                if not j.index:
                    # Explicit vector copy through a read and write pipeline.
                    self.stats['initializations']+=1
                    beats=ceil(size,c.state_width)
                    begin=max(t,self.resources['state_w'])
                    end=begin+beats+c.init+c.port_latency
                    self.resources['state_w']=end
                    s.log(j,'INITIALIZE',begin,beats,k)
                else:
                    assert j.gamma[k]<=t
                    self.stats['merges']+=1
                    self.stats['state_read']+=size-8
                    self.stats['gamma_stall']+=max(0,j.gamma[k]-ready)
                    count=s.hw.dim+1
                    lanes=min(c.fma,c.state_width//4)
                    beats=ceil(count,lanes)
                    begin=max(t,self.resources['state_r'],self.resources['state_w'])
                    issue=begin+c.port_latency
                    self.resources['state_r']=begin+beats
                    wb=issue+c.fma_latency
                    self.resources['state_w']=wb+beats
                    end=wb+beats+c.port_latency+1
                    self.stats['fma_ops']+=count
                    self.stats['fma_cycles']+=beats
                    assert count<=beats*c.fma
                    s.log(j,'FMA',issue,beats,k,ops=count,lanes=lanes)
                s.log(j,'SMU_START',t,end-t,k,version=j.index)
                s.log(j,'STATE_WRITEBACK',end-1,1,k)
                self.merge_ranges.append((t,end))
                self.stats['smu']+=end-t
                s.at(end,self.commit,j,k)
                return

    def commit(self,t,j,k):
        assert self.smu==(j,k) and k in j.out and self.completed[j.key(k)]==j.index
        self.completed[j.key(k)]+=1
        self.resources[j.key(k)]=t
        self.smu=None
        j.merged.add(k)
        self.sim.log(j,'SMU_COMPLETE',t,0,k,version=j.index+1)
        if len(j.merged)==j.r:
            assert j.pdone and j.qdone
            self.sim.life(j,'output','RELEASED',t)
            assert set(j.life.values())=={'RELEASED'}
            self.sim.log(j,'CONTEXT_RELEASE',t,0)
            if not any(x.base==j.base and x.stream==j.stream and x.seq>j.seq
                       for x in self.plan[j.seq+1:j.seq+1+self.c.streams]):
                self.sim.log(j,'RUNNING_READY',t,0,version=j.index+1)
            self.occupancy(t)
            self.live.remove(j)
            self.free.append(j.slot)
            self.occupancy(t)
            self.finished+=1
            self.end=t
            if not self.first:
                self.first=t
        self.wake(t)
