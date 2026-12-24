"""Non-preemptive packet arbitration. All classes use the same timed links."""
from dataclasses import replace
from att_dram.microarchitecture.model import ceil
from att_dram.pipeline.softmax import Softmax
from .state import Credits


class Bus:
    def __init__(self,s,name,bits):
        self.s,self.name,self.bits=s,name,bits
        self.turn=self.until=self.busy=0
        self.last=None
        self.q=[]
        self.waiting=False

    def offer(self,t,kind,amount,src,dst,state,cb,header=0):
        self.q.append((t,kind,amount,src,dst,state,cb,header))
        if not self.waiting:
            self.waiting=True
            self.s.at(max(t,self.until),self.pick)

    def pick(self,t):
        s=self.s
        c,m=s.c,s.m
        def priority(x):
            birth,k,n,src,dst,*_=x
            if t-birth>=c.aging:
                return -1,birth
            if c.arb=='rr':
                return (src-self.turn)%32,birth
            if c.arb=='attention':
                return int(k not in ('score','weight')),birth
            if c.arb=='reduce':
                return int(k!='state'),birth
            if c.arb=='dependency':
                return int(k not in ('weight','gamma','scalar') and dst!=20),birth
            return 0,birth
        i=min(range(len(self.q)),key=lambda i:priority(self.q[i]))
        birth,k,n,src,dst,state,cb,h=self.q.pop(i)
        self.turn=(src+1)%32
        direction=src>dst
        a=t+(c.turnaround if self.last is not None and direction!=self.last else 0)
        self.last=direction
        width=self.bits//8
        beats=ceil(n+h,width)
        end=a+beats
        assert a>=self.until and beats*width>=n+h
        self.busy+=beats
        self.until=end
        level=self.name.split('.')[0]
        m[level+'_busy']+=beats
        m[level+'_wait']+=a-birth
        m[k+'_wait']+=a-birth
        m[k+'_physical']+=beats*width
        m[k+'_payload']+=n
        m[k+'_packets']+=1
        if k=='state':
            m[level+'_state_physical']+=beats*width
            m['state_service']+=beats
            m['header_bytes']+=h
            m['state_latency']+=end+c.hop-birth
            s.ranges['transfer'].append((a,end))
            if level=='pch':
                m['inter_bg' if dst<16 else 'bg_pch']+=n
            elif dst<16 and src<16:
                m['bank_bank']+=n
            elif dst<20 or src<20:
                m['bank_bg']+=n
            m[level+'_state_beats']+=beats
        s.emit(a,'STATE_TRANSFER_START' if k=='state' else k.upper()+'_PACKET',state,
            duration=beats,src=src,dst=dst,link=self.name,physical=beats*width,payload=n,wait=a-birth)
        if k=='state':
            s.emit(end+c.hop,'STATE_TRANSFER_COMPLETE',state,src=src,dst=dst,link=self.name)
        s.at(end+c.hop,cb)
        if self.q:
            s.at(end,self.pick)
        else:
            self.waiting=False


class Network:
    def __init__(self,s):
        self.s=s
        self.buses={}
        self.send=[Credits(s,s.c.send,'send') for _ in range(21)]
        self.ingress=[Credits(s,s.c.fifo,'gateway') for _ in range(4)]

    def bus(self,name,width):
        if name not in self.buses:
            self.buses[name]=Bus(self.s,name,width)
        assert self.buses[name].bits==width
        return self.buses[name]

    def bg(self,g,src,dst,is_state):
        c=self.s.c
        i=int(c.duplex and src>dst)
        kind='bg'
        if is_state and c.network!='shared':
            kind='dedicated'
            if c.network=='peer' and src<16 and dst<16:
                # Fixed 1–0, 3–2 and 2–0 edges. Non-neighbors use the shared bus.
                pair=tuple(sorted((src%4,dst%4)))
                kind='peer'+str(pair[0])+str(pair[1]) if pair in ((0,1),(2,3),(0,2)) else 'bg'
            elif c.network=='peer':
                kind='bg'
        name=('peer.'+kind if kind.startswith('peer') else kind)+f'.{g}.{i}'
        return self.bus(name,c.bus)

    def route(self,src,dst,state=True):
        c=self.s.c
        def group(x):return x//4 if x<16 else x-16
        if src==dst:
            return []
        a,b=group(src),group(dst)
        if a==b:
            return [(self.bg(a,src,dst,state),src,dst)]
        p=self.bus('pch.0',c.pch)
        route=[]
        if src<16:
            route.append((self.bg(a,src,16+a,state),src,16+a))
        route.append((p,max(src,16+a),dst))
        if dst<16:
            route.append((self.bg(b,16+b,dst,state),16+b,dst))
        return route

    def message(self,t,path,k,n,state,cb):
        if not path:
            self.s.at(t,cb)
            return
        bus,src,dst=path[0]
        bus.offer(t,k,n,src,dst,state,lambda now:self.message(now,path[1:],k,n,state,cb),
                  self.s.c.header if k in ('state','scalar') else 0)

    def transfer(self,t,x,dst,cb):
        s,c=self.s,self.s.c
        src=x.node
        x.desc=replace(x.desc,destination=dst)
        s.m['transfers']+=1
        s.emit(t,'SEND_PENDING',x,dst=dst)
        s.emit(t,'STATE_SEND_REQUEST',x,dst=dst)
        def accepted(now,slot):
            def ready(at,gslot=None):
                start=s.port(at,src,'state_r',s.size)
                s.emit(now,'STATE_QUEUE_WAIT',x,duration=at-t,dst=dst)
                s.emit(start,'IN_FLIGHT',x,dst=dst)
                def complete(end):
                    commit=s.port(end,dst,'rx_w',s.size)
                    def done(time):
                        assert x.live
                        if gslot is not None:
                            self.ingress[src//4].put(time,gslot)
                        self.send[src].put(time,slot)
                        s.emit(time,'STATE_RECEIVE',x,dst=dst)
                        s.emit(time,'FORWARDED',x,dst=dst)
                        x.free(s,time)
                        cb(time)
                    s.at(commit+c.ack,done)
                s.at(start,self.message,self.route(src,dst),'state',s.size,x,complete)
            if src<16 and (dst==20 or (dst<16 and dst//4!=src//4)):
                self.ingress[src//4].get(now,ready)
            else:
                ready(now)
        self.send[src].get(t,accepted)


class RoutedSoftmax(Softmax):
    """Use 03 queue, arithmetic and completion rules, but arbitrate each packet."""
    def route(self,t,j,k,name,n,cb,reverse=False):
        p=self.s.host
        b=j.bank.id
        src,dst=(16+self.s.g,b) if reverse else (b,16+self.s.g)
        path=p.net.route(src,dst,False)
        p.at(t,p.net.message,path,name,n,None,cb)

    def send(self,t,r):
        n=r.chunks.popleft()
        j=r.job
        r.busy=True
        j.uploading+=n
        if j.uploading==j.n*j.r:
            self.s.life(j,'score','CONSUMING',t)
        a=j.bank.port(t,'score_r',4*n)
        self.m['score_bytes']+=4*n
        self.route(a,j,r.head,'score',4*n,lambda time:self.received(time,r,n))

    def result(self,t,r):
        j,k=r.job,r.head
        self.m['soft_latency']+=t-r.start
        self.intervals.append((r.start,t))
        self.s.log(j,'SOFTMAX_COMPLETE',t,0,k)
        self.m['weight_bytes']+=j.n*2
        self.m['scalar_bytes']+=8
        self.route(t,j,k,'weight',j.n*2+8,lambda now:self.writeback(now,r),True)

    def gamma(self,t,j,k):
        b=j.bank.id
        assert b not in self.gamma_busy
        self.gamma_busy.add(b)
        self.m['gamma_bytes']+=8
        self.route(t,j,k,'local_gamma',4,lambda now:self.gamma_exp(now,j,k))

    def gamma_return(self,t,j,k):
        self.route(t,j,k,'local_gamma',4,lambda now:self.gamma_finish(now,j,k),True)
