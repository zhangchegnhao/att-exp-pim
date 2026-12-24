"""Static, disjoint groups. Every task shares a controller and an event heap."""
from collections import Counter,defaultdict,deque
from math import ceil
from .simulator import ExpertSimulator,Deadlock
from .resources import EventQueue
from .mapping import make_mapping
from .memory.local_streaming_backend import Channel,TOPO

def align(x,a=1024):return (x+a-1)//a*a
def shape(p,n):
    h,i=p['hidden'],p['intermediate']
    if h%n or i%n:raise ValueError('unequal shards')
    g=max(32,p['gran'])
    gu=align(2*h,g)*(i//n)
    d=align(2*(i if p['layout']=='B' else i//n),g)*(h//n if p['layout']=='B' else h)
    return align(gu),align(d)
def capacity(p,n):
    gu,d=shape(p,n)
    usable=16384*(100-p['loss'])//100*1024
    shard=2*gu+d
    theoretical=6*p['hidden']*p['intermediate']//n
    resident=usable//shard
    return dict(banks_per_expert=n,loss_percent=p['loss'],available_per_bank=usable,shard_bytes=shard,padding=shard-theoretical,
                experts_per_ecg=resident,experts_per_8banks=resident*(8//n),unused_per_bank=usable-resident*shard,
                capacity_utilization=resident*theoretical/usable if usable else 0,
                status='PASS' if resident else 'CAPACITY_INFEASIBLE')
class Placement:
    def __init__(self,p,members,slot=0):
        n=len(members)
        if len(set(members))!=n or not set(members)<=set(range(16)):raise ValueError('physical banks')
        self.cap=cap=capacity(p,n)
        if slot<0 or slot>=cap['experts_per_ecg']:raise ValueError('CAPACITY_INFEASIBLE')
        self.bases=[(b<<24)+slot*cap['shard_bytes'] for b in members]
        self.maps=make_mapping(p['hidden'],p['intermediate'],n,p['layout'])
        self.gu,_=shape(p,n);self.align=max(32,p['gran'])
        self.p=p
    def addr(self,b,op,row,col,n):
        m=self.maps[b]
        rows,cols=(m.down_rows,m.down_cols) if op=='Down' else (m.gate_rows,(0,self.p['hidden']))
        assert rows[0]<=row<rows[1] and (col,col+n)==cols
        off={'Gate':0,'Up':self.gu,'Down':2*self.gu}[op]+(row-rows[0])*align(2*n,self.align)
        assert off+2*n<=self.cap['shard_bytes']
        return self.bases[b]+off
    def fragments(self):
        for b,m in enumerate(self.maps):
            for op in ['Gate','Up','Down']:
                lo,hi=m.down_cols if op=='Down' else (0,self.p['hidden'])
                for r in range(*(m.down_rows if op=='Down' else m.gate_rows)):
                    yield b,op,r,lo,hi,self.addr(b,op,r,lo,hi-lo)
def partition(p):
    ids=TOPO['placements'][p['placement']]
    n=len(ids)
    if p['tasks']==1:return [ids]
    if p['tasks'] not in (4,8) or p['tasks']<8//n or ids!=list(range(n)):raise ValueError('fixed 8-bank partition')
    return [list(range(j,j+n)) for j in range(0,8,n)]

class Fabric:
    """FCFS reservations. One half-duplex bus per BG and one serialized fabric.
    Cross-BG gather uses bounded staging, then explicitly writes every target."""
    def __init__(self,p):
        self.p=p
        self.free=Counter();self.trace=[];self.wait=0
    def send(self,s,op,t,src,dst,size,fanout,finish,ready):
        ids=s.members
        groups=sorted(set(i//4 for i in ids))
        root=ids[0]//4 if op=="reduction_input" and getattr(self,"local_reducer",False) else 0
        now=s.now
        def link(g,amount,senders,earliest,route='',duration=None):
            if not amount:return earliest
            inter=g=='X'
            start=max(earliest,self.free[g])
            self.wait+=start-earliest
            width=self.p['inter' if inter else 'intra']
            setup=TOPO['inter_setup'] if inter else TOPO['intra_setup']+senders*TOPO['sender_cycles']
            end=start+setup+(ceil(amount/width) if duration is None else duration(start+setup))
            self.free[g]=end
            self.trace.append(dict(task=s.tid,ecg_id=s.gid,link=g,route=route,operation=op,tile=t,bytes=amount,
                       senders=senders,ready=earliest,start=start,end=end,setup=setup,busy=end-start))
            return end
        counts=Counter(ids[j]//4 for j in src if j>=0)
        if op=='all_gather':
            unit=size//s.n
            if len(groups)==1:
                end=link(groups[0],size,s.n,now,duration=lambda a:s.zports.gather(t,unit,a))
            else:
                # Stage once on each source bus, charge a separate copy to
                # each remote BG, then drain the bounded receive buffers.
                def zphase(g,local,start):
                    stamp=start
                    step=min(self.p['intra'],self.p['z'])
                    for j,pid in enumerate(ids):
                        islocal=pid//4==g
                        if local!=islocal:continue
                        for off in range(0,unit,step):
                            pos=(j*s.i//s.n+s.tiles[t][0])*2+off
                            amt=min(unit-off,step)
                            jobs=[(u,'R' if j==u else 'W') for u,pid2 in enumerate(ids) if pid2//4==g]
                            while not all(s.zports.reserve(u,k,pos,amt,stamp,'probe',t,probe=True) for u,k in jobs):stamp+=1
                            for u,k in jobs:
                                assert s.zports.reserve(u,k,pos,amt,stamp,'broadcast_read' if k=='R' else 'remote_write',t)
                            stamp+=1
                    return stamp-start
                staged=max(link(g,counts[g]*unit,counts[g],now,'source',lambda a:zphase(g,True,a)) for g in groups)
                end=staged
                for g in groups:
                    incoming=size-counts[g]*unit
                    received=link('X',incoming,len(groups)-1,staged,f'to BG{g}')
                    end=max(end,link(g,incoming,1,received,'fanout',lambda a:zphase(g,False,a)))
        elif op=='input_broadcast':
            end=link(root,size,1,now,'input')
            for g in groups:
                if g!=root:
                    arrival=link('X',size,1,now,f'input to BG{g}')
                    end=max(end,link(g,size,1,arrival,'input'))
        else:
            # Single root reduction at BG0. Remote partials/outputs traverse
            # their own bus, the crossbar and the BG0 endpoint bus.
            unit=size//len(src)
            arrived=now
            for g in sorted(counts):
                if g!=root:
                    x=link(g,unit*counts[g],counts[g],now,'egress')
                    arrived=max(arrived,link('X',unit*counts[g],1,x,f'BG{g} to BG{root}'))
            end=link(root,size,counts[root]+len([g for g in counts if g!=root]),arrived,'endpoint')
        if op=='reduction_input':s.scratch.reserve(size,now,'reserve_partials')
        s.busy=True
        s.comms.append(dict(task=s.tid,operation=op,tile_id=t,payload_bytes=size,logical_bytes=size*fanout,
                            start_cycle=now,end_cycle=end,ready_cycle=ready))
        def complete():
            s.busy=False
            finish()
        s.queue.push(end,complete,op)

class Task(ExpertSimulator):
    def __init__(self,world,tid,gid,slot):
        self.w=world;self.gid=gid;self.tid=tid;self.members=world.groups[gid]
        self.place=Placement(world.p,self.members,slot)
        self.started=world.q.now
        super().__init__(world.cfg,experiment_id=str(tid))
        self.memory=self
        # Constructor creates only zero-time wakeups for this workload.
        assert all(t==0 for t,*_ in self.queue._heap)
        self.queue=world.q
        self.pending=deque((*job[:-1],self.started) for job in self.pending)
        self.states=self.input.buffers+[v for b in self.banks for v in b.storage.values()]
        if not self.is_b:self.states.append(self.scratch)
        for buf in self.states:
            for e in buf.trace:e['cycle']+=self.started
        self.sync=0;self.marks=defaultdict(list)
    def start(self,b,dot):
        op,t,e,r,c,n=dot
        index=self.w.idx[self.members[b]]
        assert index not in self.w.live
        addr=self.place.addr(b,op,r,c,n)
        self.w.channel.submit(index,n,addr,['Gate','Up','Down'].index(op),t,e,r,c)
        self.w.live[index]=(self,b,dot,self.now)
    def z_ready(self,b,t):
        if self.n==1 or not self.is_b:return
        self.marks['z',t].append(self.now)
        super().z_ready(b,t)
    def output_ready(self,b,t):
        self.marks['y',t].append(self.now)
        super().output_ready(b,t)
    def arbitrate(self):
        if self.busy:return
        for i,j in enumerate(self.pending):
            if j[0]=='reduction_input' and self.reducing:continue
            del self.pending[i]
            self.w.fabric.send(self,*j)
            return
    def complete(self):
        assert not self.pending and not self.reducing and not self.busy
        assert all(not b.occupied and not b.reserved for b in self.states)
        assert all(len(b.mul)==self.i//self.n and not b.busy and not b.silu and not b.up for b in self.banks)
        assert self.delivered==set(range(len(self.out_tiles)))
        assert sum(e.get('useful_macs',0) for e in self.events)==self.h*self.i*3
        assert sum(e.get('useful_adds',0) for e in self.events)==(0 if self.is_b else self.h*(self.n-1))
        self.sync=sum(sum(max(v)-x for x in v) for v in self.marks.values())
        for v in self.marks.values():assert len(v)==self.n
        c=Counter()
        for e in self.comms:c[e['operation']]+=e['logical_bytes']
        assert c['output_collection']==4*self.h
        assert c['all_gather']+c['reduction_input']==(self.n-1)*(2*self.i if self.is_b else 4*self.h)
        assert self.zports.c['local_write']==2*self.i and self.zports.c['remote_write']==2*self.i*(self.n-1)*self.is_b
        assert self.zports.c['down_read']==2*self.h*self.i
        self.end=self.now
        return dict(task=self.tid,ecg_id=self.gid,banks=self.members,base_addresses=self.place.bases,
                    start=self.started,end=self.end,queue_wait=self.started,service=self.end-self.started,
                    sync=self.sync,output_bytes=c['output_collection'],gather=c['all_gather'],reduction=c['reduction_input'])

class World:
    def __init__(self,p,config,path=None):
        self.p=p;self.cfg=config;self.groups=partition(p);self.q=EventQueue()
        self.members=[v for g in self.groups for v in g]
        self.idx={v:j for j,v in enumerate(self.members)}
        self.live={};self.fabric=Fabric(p);self.tasks=[];self.records=[]
        q=len(self.groups)
        self.waiting=[deque(range(j,p['tasks'],q)) for j in range(q)]
        self.current={}
        for j,g in enumerate(self.groups):
            if len(self.waiting[j])>capacity(p,len(g))['experts_per_ecg']:raise ValueError('CAPACITY_INFEASIBLE')
        self.q.push(0,lambda:None)
        for j in range(q):self.launch(j)
        reads=sum(ceil((hi-lo)*2/p['gran']) for b,op,r,lo,hi,a in self.tasks[0].place.fragments())
        self.expected=reads*p['tasks']
        self.channel=Channel(p,self.members,self.expected,path)
    def launch(self,j):
        i=self.waiting[j].popleft()
        s=Task(self,i,j,i//len(self.groups))
        self.current[j]=s;self.tasks.append(s)
    def drive(self):
        q=self.q;ch=self.channel;last=0
        try:
            while q:
                q.advance()
                for j,s in list(self.current.items()):
                    for b in s.banks:
                        if b.reason:b.wait[b.reason]+=q.now-last
                    if len(s.delivered)==len(s.out_tiles):
                        self.records.append(s.complete());del self.current[j]
                        if self.waiting[j]:self.launch(j)
                last=q.now
                for s in self.current.values():
                    s.arbitrate()
                    for b in s.banks:b.dispatch(False)
                if not self.live and not q:break
                stop=q._heap[0][0] if q else q.now+10000000
                mask=ch.step(stop)
                if not mask and not q:raise Deadlock('no MAC progress')
                while mask:
                    j=(mask&-mask).bit_length()-1;mask&=mask-1
                    s,b,dot,requested=self.live.pop(j)
                    op,t,e,row,col,n=dot
                    first,busy=ch.out[2*j+1:2*j+3]
                    assert requested<=first<ch.now
                    if op=='Down':s.zports.c['down_read']+=2*n
                    s.record(b,'MAC',op,t,e,ch.now,useful_macs=n,weight_row=row,col_start=col,request_cycle=requested,active_beats=busy)
                    s.events[-1].update(start_cycle=first,duration=ch.now-first)
                    q.push(ch.now,lambda bank=s.banks[b],op=op,t=t,e=e:bank.finish_mac(op,t,e),op)
            if self.live or self.current:raise Deadlock('tasks pending')
            k=ch.stats()
            assert k['accepted']==k['issued']==k['returned']==self.expected
            assert k['macs']==3*self.p['hidden']*self.p['intermediate']*len(self.records)
            assert len(self.records)==self.p['tasks'] and k['allocated_peak_bytes']<=self.p['fifo']
            assert k['refresh_count']%2==0 and q.now==max(r['end'] for r in self.records)
            return k
        finally:ch.close()
