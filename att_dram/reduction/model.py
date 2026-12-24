"""Three fidelities share reduction logic and resource constraints."""
from collections import Counter,defaultdict,deque
from dataclasses import replace
from heapq import heappop,heappush
from types import SimpleNamespace
from att_dram.microarchitecture.model import HW,ceil
from att_dram.pipeline.memory import Fabric
from .state import State,StateDescriptor,Credits
from .network import Network
from .local import Group
from .units import Units


class Fold:
    """One streaming accumulator. Incoming packets share a bounded hardware FIFO."""
    def __init__(self,p,node,count,done):
        self.p,self.node,self.count,self.done=p,node,count,done
        self.queue=deque()
        self.work=0
        self.acc=None
        self.busy=self.open=False
        self.deferred=[]
        self.register=None

    def arrive(self,t,x):
        if self.register is not None:
            self.submit(t,x)
            return
        self.deferred.append(x)
        if self.open:
            return
        self.open=True
        def admitted(now,i):
            self.register=i
            for y in self.deferred:
                self.submit(now,y)
            self.deferred.clear()
        self.p.contexts[self.node].get(t,admitted)

    def submit(self,t,x):
        p,node=self.p,self.node
        def accept(now,i):
            def ready(end):
                z=State(replace(x.desc,address=i*p.size),node,end,lambda time:p.inputs[node].put(time,i),x.depth,data=x.data)
                p.emit(end,'REMOTE_READY',z,slot=i,src=node)
                self.queue.append(z)
                self.pump(end)
            p.net.transfer(now,x,node,ready)
        p.inputs[node].get(t,accept)

    def pump(self,t):
        if self.busy or not self.queue:
            return
        x=self.queue.popleft()
        self.busy=True
        if self.acc is None:
            # Stream a FIFO read into the running-state write port.
            read=max(t,self.p.ports[self.node]['rx_r'])
            self.p.port(t,self.node,'rx_r',self.p.size)
            end=self.p.port(read+self.p.c.port_latency,self.node,'state_w',self.p.size)
            def copy(now):
                x.free(self.p,now)
                self.finish(now,State(replace(x.desc,address=self.register*self.p.size),self.node,now,
                    lambda time:self.p.contexts[self.node].put(time,self.register),x.depth,data=x.data))
            self.p.at(end,copy)
        else:
            self.p.pair(t,self.acc,x,'bg' if self.node<20 else 'pch',self.finish,False)

    def finish(self,t,x):
        self.busy=False
        self.acc=x
        self.work+=1
        if self.work==self.count:
            self.done(t,x)
        else:
            self.pump(t)


class Tree:
    """Binary/linear partner dependencies, or online pairing of arrived results."""
    def __init__(self,p,items,level,done,head):
        self.p,self.level,self.done=p,level,done
        self.total=len(items)
        self.incoming=[]
        self.pool={}
        self.parents={}
        self.online=p.c.tree in ('ready','load')
        self.serial=0
        if p.c.root=='rotate':
            k=head%len(items)
            items=items[k:]+items[:k]
        if not self.online:
            while len(items)>1:
                nxt=[]
                for i in range(0,len(items),2):
                    a=items[i]
                    if i+1==len(items):
                        nxt.append(a)
                        continue
                    b=items[i+1]
                    self.serial+=1
                    parent=100+self.serial
                    self.parents[a]=(b,parent,0)
                    self.parents[b]=(a,parent,1)
                    nxt.append(parent)
                    if p.c.tree=='linear':
                        nxt.extend(items[i+2:])
                        break
                items=nxt
            self.root=items[0]

    def arrive(self,t,x,idx):
        self.incoming.append((x,idx))
        if self.p.c.start_rule=='barrier' and len(self.incoming)<self.total:
            return
        for y,i in self.incoming:
            self.put(t,y,i,1)
        self.incoming.clear()

    def put(self,t,x,i,n):
        if n==self.total:
            self.done(t,x)
            return
        if self.online:
            if not self.pool:
                self.pool[0]=(x,n)
                return
            a,w=self.pool.pop(0)
            b=x
            parent=0
            if self.p.c.tree=='load':
                def load(z):
                    bank=self.p.banks[z.node]
                    return (bool(bank.pu or bank.smu),len(bank.remote_queue),len(bank.live),
                            len(self.p.remote[z.node].held),z.time)
                if load(b)<load(a):
                    a,b=b,a
        else:
            other,parent,right=self.parents[i]
            if other not in self.pool:
                self.pool[i]=(x,n)
                return
            old,w=self.pool.pop(other)
            a,b=(old,x) if right else (x,old)
        self.p.pair(t,a,b,self.level,lambda end,z:self.put(end,z,parent,n+w),True)


class Model(Units):
    def __init__(self,spec,opts=None,trace=False,legacy=False,values=None):
        self.spec,self.legacy,self.trace,self.values=spec,legacy,trace,values
        self.results={}
        conf={**spec['pipeline'],**spec['default'],**(opts or {})}
        conf['contexts']=1 if conf['arch']=='A' else 2
        self.c=c=SimpleNamespace(**conf)
        assert c.design in ('R0','R1','R2','R3') and 0<c.participants<=16
        self.heads=c.group*c.kv_groups
        assert c.group%min(c.group,c.active)==0 and c.active<=8
        self.hw=replace(HW(**spec['pu']),block=c.block,bw=32)
        self.size=4*(self.hw.dim+2)
        self.events=[]
        self.now=self.serial=0
        self.m=Counter()
        self.rows=[]
        self.ranges=defaultdict(list)
        self.by_node=defaultdict(list)
        self.shards=defaultdict(list)
        self.portions={}
        self.expected={}
        self.local={}
        self.final={}
        self.bg_ready={}
        self.pch_ready={}
        self.first_reduce=10**20
        self.depth=0
        self.ports=defaultdict(Counter)
        self.exp=Counter()
        self.fma_until=Counter()
        self.recip=self.vector=self.conversion=0
        self.net=Network(self)
        self.remote=[Credits(self,1 if c.reuse_page else c.remote,'remote') for _ in range(16)]
        self.page_waiters=[]
        self.inputs={i:Credits(self,c.fifo,'fifo') for i in range(16,21)}
        self.contexts={i:Credits(self,c.pcontexts if i==20 else c.active,'pcontext' if i==20 else 'bcontext')
                       for i in range(16,21)}
        self.gcredits={i:Credits(self,c.gamma_slots,'gamma_queue') for i in range(16,21)}
        self.out=Credits(self,c.out_slots,'output_slot')
        self.d=Fabric(dict(spec['memory'],banks=4 if legacy else 16),c,[] if trace and c.level==3 else None)
        self.groups=[Group(self,g) for g in range(4)]
        self.banks=[b for group in self.groups for b in group.banks]
        self.pending_heads=defaultdict(list)
        self.roots={}
        self.upper={}
        self.participants={}
        self.local_intervals=[]
        self.assign()
        for i,pool in enumerate(self.pools()):
            pool.index=i

    def at(self,t,fn,*args):
        assert t>=self.now,(t,self.now,fn)
        self.serial+=1
        heappush(self.events,(t,self.serial,fn,args))

    def emit(self,t,event,state=None,**fields):
        if not self.trace:
            return
        row=dict(cycle=t,event=event)
        if state is not None:
            x=state.desc
            row.update(request=x.request,head=x.head,layer=x.layer,kv=x.kv,die=x.die,pch=x.pch,
                bg=x.bg,bank=x.bank,owner=state.node,version=x.version,valid=x.valid,shard=x.shard,
                tokens=x.coverage.bit_count(),coverage=hex(x.coverage),address=x.address,destination=x.destination,depth=state.depth)
        row.update(fields)
        self.rows.append(row)

    def assign(self):
        c=self.c
        n=c.participants
        ids=list(range(n))
        if c.spread:
            assert 1<=c.spread<=min(n,4) and n<=4*c.spread
            ids=[i%c.spread*4+i//c.spread for i in range(n)]
        for stream in range(c.streams):
            banks=ids[:]
            if c.pattern=='balanced':
                banks=[(x+stream)%16 for x in banks]
            if c.pattern=='hot' and stream%2:
                banks=ids[:max(1,n//4)]
            coverage=Counter()
            for i in range(ceil(c.length,c.block)):
                b=banks[i%len(banks)]
                count=min(c.block,c.length-i*c.block)
                self.shards[stream,b].append((i,count))
                coverage[b]|=((1<<count)-1)<<(i*c.block)
            for b,v in coverage.items():
                self.portions[stream,b]=v
            self.participants[stream]=sorted(coverage)
            for h in range(self.heads):
                key=(stream,c.layer,h,c.kv+h//c.group)
                self.expected[key]=(1<<c.length)-1
                self.build(key)

    def build(self,key):
        c=self.c
        ids=self.participants[key[0]]
        groups=sorted(set(b//4 for b in ids))
        def final(t,x):
            self.depth=max(self.depth,x.depth)
            self.normalize(t,x)
        if c.design=='R0':
            self.upper[key]=Fold(self,20,len(ids),final)
            return
        if c.design=='R2':
            end=Fold(self,20,1,final)
            self.upper[key]=Tree(self,groups,'pch',end.arrive,key[2])
        else:
            self.upper[key]=Fold(self,20,len(groups),final)
        for g in groups:
            def done(t,x,g=g):
                self.bg_ready[key,g]=t
                self.emit(t,'BG_STATE_READY',x,src=x.node)
                if c.design=='R2':
                    self.upper[key].arrive(t,x,g)
                else:
                    self.upper[key].arrive(t,x)
            members=[b for b in ids if b//4==g]
            self.roots[key,g]=(Fold(self,16+g,len(members),done) if c.design=='R1' and len(members)>1
                               else Tree(self,members,'bg',done,key[2]))

    def receive_slot(self,t,root,cb):
        def allocated(now,i):
            if self.c.reuse_page:
                self.page_waiters.append((root,now,cb,i))
                self.page_pump(now)
            else:
                cb(now,i)
        self.remote[root].get(t,allocated)

    def page_pump(self,t):
        for task in self.page_waiters[:]:
            root,birth,cb,i=task
            b=self.banks[root]
            if not b.live and not b.borrowed:
                assert len(b.free)==self.c.contexts
                self.page_waiters.remove(task)
                b.borrowed=True
                self.m['page_allocation_wait']+=t-birth
                self.at(t,cb,i)

    def leaf(self,t,b,stream,h,version,release):
        c=self.c
        key=(stream,c.layer,h,c.kv+h//c.group)
        assert (key,b) not in self.local
        self.local[key,b]=t
        def retire(now,release=release):
            self.m['residency']+=now-t
            self.m['max_residency']=max(self.m['max_residency'],now-t)
            release(now)
        desc=StateDescriptor(stream,c.layer,h,key[-1],0,0,b//4,b%4,1<<b,version,True,
                self.portions[stream,b],(stream*c.active+h%c.active)*self.size,-1)
        x=State(desc,b,t,retire,data=None if self.values is None else self.values[b,h])
        self.emit(t,'LOCAL_STATE_READY',x,src=b)
        self.emit(t,'STATE_DESCRIPTOR_READY',x,src=b)
        if c.baseline:
            x.free(self,t)
            return
        if c.start_rule=='barrier':
            wait=self.pending_heads[key]
            wait.append(x)
            if len(wait)<len(self.participants[stream]):
                return
            for y in wait:
                self.submit_leaf(t,y)
            wait.clear()
        else:
            self.submit_leaf(t,x)

    def submit_leaf(self,t,x):
        key,b=x.desc.key,x.node
        if self.c.design=='R0':
            self.upper[key].arrive(t,x)
        else:
            target=self.roots[key,b//4]
            if isinstance(target,Tree):
                target.arrive(t,x,b)
            else:
                target.arrive(t,x)

    def run(self):
        c=self.c
        if c.level==3:
            for g in self.groups:
                g.plan()
        else:
            for k in self.expected:
                stream,_,h,_=k
                for i,b in enumerate(self.participants[stream]):
                    a=c.arrivals
                    when=(a[i*self.heads+h] if c.level==2 else a[i%len(a)] if a else 0)
                    self.at(when,self.leaf,b,stream,h,len(self.shards[stream,b]),lambda t:None)
        while self.events:
            t,_,fn,args=heappop(self.events)
            self.now=t
            fn(t,*args)
        for b in self.banks:
            b.switch(self.now,'idle')
            assert b.finished==len(b.plan) and not b.live and not b.owned and not b.remote_queue,(
                b.id,len(b.plan),b.finished,len(b.owned),b.remote_busy,vars(c))
            assert not b.borrowed and not b.remote_busy
        assert len(self.local)==sum(map(len,self.participants.values()))*self.heads
        assert not self.page_waiters
        assert all(not x.held and not x.wait for x in self.pools())
        assert all(not g.bg.requests for g in self.groups)
        if c.baseline:
            return max(self.local.values())
        assert set(self.final)==set(self.expected)
        assert self.m['bg_merges']+self.m['pch_merges']==len(self.local)-len(self.final)
        assert self.m['cross_exp']==(0 if c.ideal_gamma else len(self.local)-len(self.final)-self.m['empty_bypass'])
        assert self.now==max(self.final.values())
        from .stats import summarize
        return summarize(self)

    def pools(self):
        return [*self.remote,*self.net.send,*self.net.ingress,*self.contexts.values(),*self.inputs.values(),
                *self.gcredits.values(),self.out]
