from collections import Counter
from dataclasses import replace
from heapq import heappush,heappop
from types import SimpleNamespace
import statistics
from att_dram.memory.append import Buffer,writes
from att_dram.memory.layout import Layout
from att_dram.microarchitecture.model import HW,ceil
from .memory import Fabric,Transfer
from .bank import Job,Bank
from .softmax import Softmax


def union(ranges):
    x=total=0
    for a,b in sorted(ranges):
        total+=max(0,b-max(a,x))
        x=max(b,x)
    return total


def overlap(a,b):
    i=j=n=0
    while i<len(a) and j<len(b):
        n+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<b[j][1]:
            i+=1
        else:
            j+=1
    return n


IDLE=('queue_stall','soft_wait','state_wait','context_full','merge_blocked','barrier',
      'idle','output_conflict','vtb_wait')


class ACG:
    def __init__(self,spec,options,trace=False,debug=False):
        self.spec=spec
        self.c=c=SimpleNamespace(**{**spec['default'],**options})
        assert c.arch in 'ABCD' and c.contexts>=1 and c.active<=8
        self.hw=h=replace(HW(**spec['pu']),block=c.block,bw=32)
        self.events=[]
        self.count=self.now=self.clock=self.iteration=self.ideal_end=0
        self.detail=trace or debug
        self.debug=debug
        self.logbook=[]
        self.stats=Counter()
        self.d=Fabric(spec['memory'],c,[] if debug else None)
        m=self.d.m
        assert c.quantum<=self.d.limit and c.pages in (1,2)
        self.layouts_banks=range(m['banks'])
        self.banks=[Bank(self,b) for b in self.layouts_banks]
        self.bg=Softmax(self)
        self.buf=Buffer(self.d,c.slots,h.tile,h.dim)
        length=max(c.loads)*m['banks']*h.block if c.loads else c.length+c.decode
        self.maps=[Layout(c.layout,h.dim,h.block,h.tile,length,h.word,m,stream=i,domain=c.streams)
                   for i in range(c.streams)]
        self.pending=[set() for a in self.maps]
        self.bankrows=[]
        self.steps=[]
        self.dispatch_time=-1

    def at(self,t,fn,*args):
        assert t>=self.now,(t,self.now,fn)
        self.count+=1
        heappush(self.events,(t,self.count,fn,args))

    def log(self,j,op,t,duration,head=-1,**extra):
        if self.detail:
            self.logbook.append(dict(step=self.iteration,cycle=t,duration=duration,event=op,
                request=j.stream,layer=0,bank=j.bank.id,kv=0,head=j.base+head if head>=0 else -1,
                batch=j.base,block=j.i,context=j.slot,**extra))

    def life(self,j,p,state,t):
        chain=['FREE','ALLOCATED','PRODUCING','READY','CONSUMING','RELEASED']
        old=j.life.get(p,'FREE')
        assert chain.index(state)>chain.index(old),(p,state,old)
        for x in chain[chain.index(old)+1:chain.index(state)+1]:
            j.life[p]=x
            self.log(j,'BUFFER',t,0,page=p,state=x)
        if state=='RELEASED':
            self.log(j,'BUFFER',t,0,page=p,state='FREE')

    def dispatch(self,t):
        for b in self.banks:
            b.prepare(t)
            b.merge(t)
        if not self.c.sync:
            for b in self.banks:
                todo=b.next_task(t)
                if todo:
                    b.launch(t,*todo)
            return
        # Common phase boundary. Retire banks with no remaining PU work.
        active=[b for b in self.banks if b.pcount<len(b.plan) or b.pu]
        pairs=[(b,b.next_task(t)) for b in self.banks]
        ready=[(b,x) for b,x in pairs if b in active and x]
        if ready and len(ready)==len(active):
            kinds={x[0] for b,x in ready}
            if len(kinds)>1:
                # Tail banks with fewer tasks must not start an extra phase.
                if all(b.can_pv() for b in active):
                    ready=[(b,('pv',next(j for j in b.live if not j.pstarted))) for b in active]
                else:
                    ready=[(b,x) for b,x in ready if x[0]=='qk']
                    for b in active:
                        if not b.pu and not any(a is b for a,_ in ready):
                            b.switch(t,'barrier')
            for b,x in ready:
                b.launch(t,*x)
        else:
            for b,x in ready:
                b.switch(t,'barrier')

    def flush_done(self,t,b):
        b.flush=False
        b.wake(t)

    def append(self,t):
        c=self.c
        buf=self.buf
        buf.now=t
        deferred=[]
        for a in self.maps:
            buf.command(writes(a,False,[self.length-1]),'append_k')
            if a.token:
                buf.command(writes(a,True,[self.length-1]),'append_v')
            else:
                # A shared tile slot may not be reassigned while a write is pending.
                later=c.streams==1
                reqs=buf.push((a.stream,0),a,self.length-1,defer=later)
                if later and reqs:
                    deferred.append(reqs)
        self.pending=[buf.pending(a) for a in self.maps]
        for reqs in deferred:
            b=self.banks[reqs[0][0]]
            b.flush=True
            def complete(now,answers,b=b):
                end=ceil(max(answers.values()),self.d.pu)
                self.stats['flush_span']+=end-buf.now
                self.at(end,self.flush_done,b)
            Transfer(self,buf.now,'vtb_flush',reqs,complete)
        return buf.now

    def one(self,length):
        self.length=length
        c=self.c
        for b in self.banks:
            b.reset(self.now)
        begin=self.now
        start=self.append(begin) if c.decode else begin
        for b in self.banks:
            b.since=b.begin=b.hold=start
            indices=([b.id+4*x for x in range(c.loads[b.id])] if c.loads
                     else range(b.id,ceil(length,c.block),4))
            for base in range(0,c.group,c.active):
                for i in indices:
                    n=c.block if c.loads else min(c.block,length-i*c.block)
                    for a in self.maps:
                        b.plan.append(Job(b,len(b.plan),a,i,n,base,min(c.active,c.group-base)))
        self.at(start,self.dispatch)
        while self.events:
            t,_,fn,args=heappop(self.events)
            self.now=t
            fn(t,*args)
        end=self.now
        assert not self.bg.requests and not self.bg.gamma_busy
        for b in self.banks:
            assert not b.live and b.finished==len(b.plan) and not b.pu and not b.smu,(
                vars(c),b.id,b.finished,len(b.plan),b.reason)
            b.switch(end,'idle')
            z=b.stats
            assert sum(z[x] for x in IDLE)+z['qk']+z['pv']==end-start
            assert z['macs']==sum(j.n*j.r*2*self.hw.dim for j in b.plan)
            assert z['initializations']+z['merges']==sum(j.r for j in b.plan)
            assert z['gamma_ops']==z['merges']
            hidden=overlap(b.pu_ranges,b.merge_ranges)
            if c.arch in 'AB':
                assert hidden==0
            z['hidden']=hidden
            z['tail']=max(0,b.end-b.pu_ranges[-1][1]) if b.pu_ranges else 0
            z['work']=b.finished
            z['occupancy']=b.occupied
            z['bank_time']=max(0,b.end-start)
            self.stats.update(z)
            self.bankrows.append(dict(bank=b.id,step=self.iteration,start=start,end=max(start,b.end),
                first=b.first,peak=b.peak,blocks=b.finished,**dict(z)))
            self.stats['peak_context']=max(self.stats['peak_context'],b.peak)
        first=min(b.first for b in self.banks if b.first)
        last=max(b.end for b in self.banks)
        starts=[x for b in self.banks for x in b.starts]
        self.steps.append(dict(step=self.iteration,length=length,append=start-begin,acg=end-start,
            first=first-start,last=last-start,drain=end-max(starts),finish=end))
        self.stats['acg']+=end-start
        self.stats['append']+=start-begin

    def run(self):
        c=self.c
        if c.decode:
            for a in self.maps:
                if c.length:
                    self.buf.command(writes(a,False,range(c.length)),'prefill_k')
                    if a.token:
                        self.buf.command(writes(a,True,range(c.length)),'prefill_v')
                    else:
                        for i in range(c.length):
                            self.buf.push((a.stream,0),a,i)
            self.now=self.buf.now
        prefill=self.now
        for step in range(c.decode or 1):
            self.iteration=step
            self.one(c.length+step+1 if c.decode else c.length)
        final=self.now
        self.buf.now=final
        self.buf.drain()
        end=self.buf.now
        s=self.stats
        if c.decode:
            assert self.d.stats['write_bytes']-self.d.stats['masked_bytes']==4*self.hw.dim*c.streams*(c.length+c.decode)
        assert prefill+s['append']+s['acg']+end-final==end
        if not (c.ideal or c.disable_bg):
            assert s['requests']==s['initializations']+s['merges']
            assert s['score_bytes']==2*s['weight_bytes']==s['macs']*2//self.hw.dim
            assert s['scalar_bytes']==8*s['requests']
            assert s['fma_ops']==(self.hw.dim+1)*s['merges']
        keys=('acg work macs issues qk pv smu requests soft_latency service soft_exp_ops gamma_ops '
              'exp_cycles gamma_exp_wait soft_exp_wait gamma_latency gamma_stall queue_full_wait queue_wait '
              'queue_max_wait queue_peak queue_area bus_cycles bus_wait bus_physical score_bytes weight_bytes '
              'scalar_bytes gamma_bytes score_transfer_cycles weight_transfer_cycles state_read state_write '
              'gather_backpressure gather_wait gather_rd gather_wr gather_rcycles gather_wcycles early_pages vtb_bypass flush_span '
              'partial_read_bytes partial_write_bytes fma_ops fma_cycles initializations merges '
              'dependency smu_wait hidden tail occupancy peak_context port_read port_write '
              'memory fill operand raw context buffer_read buffer_write drain reduction backpressure').split()
        row={x:s[x] for x in [*keys,*IDLE]}
        n=s['acg']
        bn=n*len(self.banks)
        soft=union(self.bg.intervals)
        service=sorted(a for a,b in self.bg.intervals)
        times=[b['bank_time'] for b in self.bankrows if b['work']]
        # Per-bank consecutive starts, exclude the first and final gap for steady state.
        diffs=[y-x for b in self.banks for x,y in zip(b.starts[1:-2],b.starts[2:-1])]
        rates=[r['work']/r['bank_time'] for r in self.bankrows if r['work']]
        assert soft<=n and s['smu']<=bn and s['bus_cycles']<=n*(1+c.duplex)
        row.update(total=end,prefill=prefill,append=s['append'],final_drain=end-final,
            mean_bank=sum(times)/len(times),first=self.steps[0]['first'],last=self.steps[-1]['last'],
            pipeline_drain=self.steps[-1]['drain'],steady_ii=statistics.mean(diffs) if diffs else None,
            throughput=s['work']/n,pu_busy=(s['qk']+s['pv'])/bn,useful=s['macs']/(bn*self.hw.lanes),
            soft_busy=soft/n,soft_cycles=soft,exp_util=(s['soft_exp_ops']+(s['gamma_ops'] if c.gamma!='local' else 0))*c.exp_ii/(n*c.exp),
            soft_ii=(service[-1]-service[0])/(len(service)-1) if len(service)>1 else None,
            soft_service=s['service']/max(1,s['requests']),soft_compute=s['soft_latency']/max(1,s['requests']),
            queue_mean=s['queue_area']/n,wait_mean=s['queue_wait']/max(1,s['requests']),
            smu_busy=s['smu']/bn,smu_idle=bn-s['smu'],fma_util=s['fma_ops']/(bn*c.fma),
            bus_util=s['bus_cycles']/(n*(1+c.duplex)),hidden_ratio=s['hidden']/max(1,s['smu']),
            exposed=s['smu']-s['hidden'],fairness=sum(rates)**2/(len(rates)*sum(x*x for x in rates)),
            gather_util=(s['gather_rcycles']+s['gather_wcycles'])/(bn*c.gather_ports),
            context_util=s['occupancy']/(bn*c.contexts),partial=s['partial_read_bytes']+s['partial_write_bytes'],
            **self.d.summary())
        row['dram_busy']=row['bank_busy_cycles']/(4*end)
        for key in ('spills','reloads','spill_bytes','reload_bytes','flushes','full_stall','transpose_cycles','flush_blocking'):
            row['vtb_'+key]=self.buf.stats[key]
        return row
