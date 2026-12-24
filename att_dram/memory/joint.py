"""ATT-EXP-01 Phase with a replacement event source for local operand words."""
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from att_dram.microarchitecture.model import Mode, Bus, ceil, STALLS
from att_dram.microarchitecture.simulator import Phase
from att_dram.microarchitecture.resources import resources
from .layout import Layout
from .timing import DRAM


@lru_cache(maxsize=256)
def order(hw,mode,g,n,phase):
    """Extract host-independent operand order from the unmodified PU sequencer."""
    sim = Phase(hw,mode,g,(True,)*n,phase)
    fetch = sim.bus.fetch
    tags = []
    def record(slot,count,tag):
        tags.append((tag,count))
        return fetch(slot,count,tag)
    sim.bus.fetch = record
    sim.run()
    return tuple(tags)


class Feed(Bus):
    def __init__(self,sim,layout,dram,block,origin,pending,flush):
        super().__init__(sim.h,sim.emit)
        self.d,self.a,self.origin = dram,layout,origin
        self.b,self.local = layout.shard(block*layout.block)
        self.pv = sim.phase=='pv'
        self.tags = order(sim.h,sim.mode,sim.g,len(sim.valid),sim.phase)
        self.gather = self.pv and layout.token
        self.m = layout.mem
        self.gbytes = (self.m['gather'] if layout.name=='A' else self.m['transpose']) if self.gather else 0
        self.window = self.gbytes//(2*sim.h.word) if self.gather else min(sim.h.prefetch,dram.limit)
        if self.window<1:
            raise ValueError('gather page cannot hold a word')
        self.pending = pending
        self.flush = flush
        self.replies = []
        self.port = self.store = self.byport = 0
        self.mem_end = self.origin
        self.extra = Counter()
        self.seen = set()
        self.release = [0,0]
        self.index = 0
        self.previous = -1
        self.pref = sim.h.prefetch

    def fill(self,i):
        a,d,b,h = self.a,self.d,self.b,self.h
        burst = a.burst
        # A/E reserve ping-pong gather storage. Other layouts reserve exactly
        # one finite operand FIFO window. No logical row can issue twice for free.
        end = min(i+self.window,len(self.tags))
        page = (i//self.window)%2
        freed = (self.release[page] if self.gather else
                 self.promoted[end-self.pref-1] if end>self.pref else 0)
        start = self.origin+freed*d.pu
        requests = {}
        dependencies = []
        for (batch,ti,row,off),count in self.tags[i:end]:
            local = self.local+ti*h.tile+off
            bypass = 0
            if not self.pv:
                offsets = a.segment(False,self.local+row,off,count)
            elif self.pending:
                offsets = set()
                for t in range(local,local+count):
                    if (b,t) in self.pending:
                        bypass += 2
                    else:
                        offsets.add(a.offset(True,t,row)//burst*burst)
                offsets = sorted(offsets)
            elif self.gather:
                offsets = [a.offset(True,t,row)//burst*burst for t in range(local,local+count)]
            else:
                offsets = a.segment(True,local,row,count)
            keys = [(b,x,False) for x in offsets]
            for key in keys:
                requests[key] = None
            dependencies.append((keys,bypass))
        reads = [(*key,None) for key in requests]
        if self.gather:
            # Select useful FP16 elements at insertion. Surplus burst bytes
            # still consume both the bus and input port but no storage slots.
            assert sum(2*count for _,count in self.tags[i:end]) <= self.gbytes//2
            reads.sort()
        self.extra['rereads'] += sum(key in self.seen for key in requests)
        self.seen.update(requests)
        if self.flush:
            # Pending V flush and QK read are disjoint. Interleave arrival
            # positions, then arbitrate inside the configured queue.
            while self.flush and len(reads)<d.limit:
                reads.insert(0,self.flush.pop(0))
        ans = d.submit(reads,start)
        if self.flush and end==len(self.tags):
            d.submit(self.flush,start)
            self.flush.clear()
        self.mem_end = max(self.mem_end,d.link)
        # Gather writes can stream with physical delivery. Each word pays both
        # insertion and extraction. Independent 1R/1W local ports.
        if self.gather:
            for at in sorted(t for key,t in ans.items() if not key[2]):
                self.store = max(self.store,ceil(at-self.origin,d.pu))+ceil(burst,self.m['local_width'])
                self.extra['gather_writes'] += burst
        for keys,by in dependencies:
            at = max((ans[key] for key in keys),default=start)
            available = ceil(at-self.origin,d.pu)
            if by:
                self.byport = max(freed,self.byport)+ceil(by,self.m['vtb_width'])
                available = max(available,self.byport+self.m['local_latency'])
                self.extra['bypass_bytes'] += by
            if self.gather:
                available = max(self.store,available)
            elif len(keys)!=1 or h.word!=burst or (self.pv and a.T*2<burst):
                self.port = max(self.port,available)+ceil(h.word,self.m['local_width'])
                self.extra['select_bytes'] += h.word
                available = self.port
            self.replies.append(available)

    def fetch(self,slot,useful,tag):
        i = self.index
        self.index += 1
        assert self.tags[i]==(tag,useful)
        if i==len(self.replies):
            self.fill(i)
        available = self.replies[i]
        # Queue and latch credits depend on the actual preceding MAC issues.
        if self.gather:
            # Extraction must hold the gather page until an actual FIFO credit.
            credit = self.promoted[i-self.pref] if i>=self.pref else 0
            self.port = max(self.port,available,credit)+ceil(self.h.word,self.m['local_width'])
            self.extra['gather_reads'] += self.h.word
            available = self.port+self.m['local_latency']
            self.release[(i//self.window)%2] = self.port
        ready = max(available,self.free[slot],self.previous+1)
        self.previous = self.last = ready
        self.sent.append(i)
        self.promoted.append(ready)
        self.bytes += useful*2
        self.blocked += ready-available
        self.emit('ready',ready,1,tag,i)
        return ready


class Joint:
    def __init__(self,layout,hw,mode,g,dram=None,pu_trace=None):
        self.a,self.mode,self.g = layout,mode,g
        # Phase checks logical latch bandwidth. Physical beats are enforced by DRAM.
        self.h = replace(hw,block=layout.block,dim=layout.dim,tile=layout.step,word=layout.word,bw=layout.word)
        self.d = dram or DRAM(layout.mem)
        self.pu_trace = pu_trace
        self.now = 0

    def phase(self,block,n,phase,pending,flush):
        d = self.d
        d.label = phase
        origin = self.now*d.pu
        before = d.stats['read_bytes']
        trace = [] if self.pu_trace is not None else None
        sim = Phase(self.h,self.mode,self.g,(True,)*n,phase,trace)
        sim.bus = feed = Feed(sim,self.a,d,block,origin,pending,flush)
        s = sim.run()
        assert feed.index==len(feed.tags)
        if trace is not None:
            for event in trace:
                event.update(block=block,global_cycle=self.now+event['cycle'])
            self.pu_trace.extend(trace)
        s.update(feed.extra)
        s['array_bytes'] = d.stats['read_bytes']-before
        s['mem_span'] = max(0,ceil(feed.mem_end-origin,d.pu))
        self.now += s['cycles']
        assert feed.mem_end<=self.now*d.pu or phase=='qk'
        return s

    def read(self,n,pending=(),flush=None):
        h,d = self.h,self.d
        q,v = Counter(),Counter()
        start = self.now
        initial = d.stats.copy()
        for i in range(ceil(n,h.block)):
            size = min(h.block,n-i*h.block)
            q.update(self.phase(i,size,'qk',(),flush))
            if flush is not None:
                assert not flush
                # All flushed values commit before any PV uses them.
                fence = max(0,ceil(d.link,d.pu)-self.now)
                q['fence'] += fence
                q['cycles'] += fence
                self.now += fence
            v.update(self.phase(i,size,'pv',pending,None))
        s = q+v
        elapsed = self.now-start
        assert elapsed==s['cycles']==sum(s[k] for k in STALLS)+s['issues']+s['fence']
        assert s['macs']==2*n*h.dim*self.g
        assert s['array_bytes']==d.stats['read_bytes']-initial['read_bytes']
        stalls = s['memory']+s['fill']
        return dict(qk_cycles=q['cycles'],pv_cycles=v['cycles'],cycles=elapsed,
            qk_memory_span=q['mem_span'],pv_memory_span=v['mem_span'],write_fence=s['fence'],
            qk_bytes=q['array_bytes'],pv_bytes=v['array_bytes'],useful_bytes=s['useful'],
            transferred=s['array_bytes'],physical_reads=s['array_bytes']//d.burst,
            logical_words=s['words'],operand_delivery_bytes=s['delivery'],rereads=s['rereads'],
            gather_reads=s['gather_reads'],gather_writes=s['gather_writes'],select_bytes=s['select_bytes'],
            bypass_bytes=s['bypass_bytes'],partial_traffic=v['partial_read_bytes']+v['partial_write_bytes'],
            partial_capacity=(h.dim*self.mode.r*4 if v['partial_read_bytes'] else 0),
            macs=s['macs'],issues=s['issues'],utilization=s['macs']/(elapsed*h.lanes),
            lane_util=s['macs']/(s['issues']*h.lanes),pv_lane_util=v['macs']/(v['issues']*h.lanes),
            qk_bw=q['array_bytes']/q['cycles'],pv_bw=v['array_bytes']/v['cycles'],
            effective_bw=s['array_bytes']/elapsed,read_amp=s['array_bytes']/s['useful'],
            stall_ratio=stalls/elapsed,**{k:s[k] for k in STALLS})


def hardware(a,hw,mode,vtb=0,slots=1):
    h = replace(hw,block=a.block,tile=a.step,dim=a.dim)
    old = resources(h,mode)
    gather = a.mem['gather'] if a.name=='A' else a.mem['transpose'] if a.name=='E' else 0
    ports = 2*int(vtb>0)+2*int(gather>0)
    mux = (16*h.lanes if gather or vtb else 0)
    return dict(gather_bytes=gather,vtb_bytes=vtb,metadata=slots*a.mem['tag_bytes'] if vtb else 0,
                latch_bytes=old['latch_bits']//8,system_context=old['context_bytes'],
                score_bytes=old['score_bits']//8,weight_bytes=old['weight_bits']//8,
                running_reserved=old['running_reserved'],block_scalar=old['scalar_reserved'],
                local_ports=ports,transpose_mux_bits=mux,controller_bits=old['controller_bits'],
                address_kind='token_stride' if a.token else 'column_stride' if a.name=='B' else 'tile_stride',
                extra_buffer=gather+vtb)


def read_case(m,h,name,n,g,r,tile=None,pu='temporal',trace=None,commands=None):
    a = Layout(name,h.dim,h.block,tile or h.tile,n,h.word,m)
    mode = Mode(pu,r)
    d = DRAM(m,commands)
    j = Joint(a,h,mode,g,d,trace)
    run = j.read(n)
    vtb = a.T*h.dim*2 if name in ('C','D') else 0
    return dict(layout=name,length=n,g=g,mode=mode.label,lanes=h.lanes,block=h.block,dim=h.dim,
        tile=a.T,compute_tile=a.step,word=h.word,burst=m['burst'],row_size=m['row'],link=m['link'],
        page=m['page'],refresh=m['refresh'],alignment=m['alignment'],**run,**d.summary(),
        **a.capacity(n),**hardware(a,h,mode,vtb))
