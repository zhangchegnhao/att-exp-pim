"""Tagged write-back transpose pages, masked physical writes and immediate bypass."""
from collections import OrderedDict, Counter
from dataclasses import dataclass, field
import numpy as np
from att_dram.microarchitecture.model import Mode, ceil
from .joint import Joint, hardware
from .layout import Layout
from .timing import DRAM


def writes(a, v, tokens, first=0, stop=None):
    """Return masks as enabled-byte counts after coalescing contiguous runs."""
    stop = a.dim if stop is None else stop
    out = Counter()
    for t in tokens:
        bank,local = a.shard(t)
        if not v or a.token:
            start = a.offset(v,local,first)
            end = start+2*(stop-first)
            for x in a.segment(v,local,first,stop-first):
                out[bank,x] += min(end,x+a.burst)-max(start,x)
        else:
            for f in range(first,stop):
                off = a.offset(v,local,f)
                out[bank,off//a.burst*a.burst] += 2
    return [(b,x,True,size) for (b,x),size in sorted(out.items())]


@dataclass
class Page:
    a: Layout
    entries: list = field(default_factory=list)
    dirty: list = field(default_factory=list)


class Buffer:
    def __init__(self,dram,slots,tokens,features,scope='local',copies=1,shadow=None):
        self.d,self.m = dram,dram.m
        self.slots,self.tokens,self.features = slots,tokens,features
        self.scope,self.copies = scope,copies
        self.pages = {}
        self.spilled = {}
        self.stats = Counter()
        self.now = 0
        self.shadow = shadow
        self.read_free = self.write_free = 0
        self.active = set()

    def key(self,stream,a,t):
        bank,local = a.shard(t)
        domain = bank if self.scope=='local' else a.group
        return domain,(stream,a.kv,bank,local//a.T,local%a.T//self.tokens)

    def store(self,a,t,tensor):
        if self.shadow is not None:
            for f,x in enumerate(tensor):
                addr = a.address(True,t,f)
                assert addr not in self.shadow
                self.shadow[addr] = x

    def command(self,reqs,label):
        self.d.label = label
        if reqs:
            self.d.submit(reqs,self.now*self.d.pu)
            self.now = max(self.now,ceil(self.d.link,self.d.pu))

    def flush(self,pool,key,spill=False,defer=False):
        p = pool.pop(key)
        a = p.a
        start = self.now
        reqs = []
        self.stats['flushes'] += 1
        count = len(p.dirty)
        assert count
        for j in range(0,a.dim,self.features):
            end = min(a.dim,j+self.features)
            reqs.extend(writes(a,True,p.dirty,j,end))
            size = (end-j)*count*2
            self.read_free = max(self.now,self.read_free)+self.m['setup']+ceil(size,self.m['vtb_width'])
            self.stats['transpose_cycles'] += self.m['setup']+ceil(size,self.m['vtb_width'])
            self.stats['vtb_read_bytes'] += size
            self.stats['subflushes'] += 1
        self.now = self.read_free
        for t in p.dirty:
            self.active.discard((a.stream,*a.shard(t)))
            if self.shadow is not None:
                self.store(a,t,dict(p.entries)[t])
        if spill:
            self.stats['spills'] += 1
            self.stats['spill_bytes'] += a.burst*len(reqs)
            self.spilled[key] = [t for t,_ in p.entries]
        if not defer:
            self.command(reqs,'spill' if spill else 'flush')
        else:
            self.stats['deferred_bytes'] += a.burst*len(reqs)
        self.stats['flush_blocking'] += self.now-start
        return reqs

    def push(self,stream,a,t,value=None,defer=False):
        domain,key = self.key(stream,a,t)
        pool = self.pages.setdefault(domain,OrderedDict())
        start = self.now
        if key not in pool:
            if len(pool)>=self.slots*self.copies:
                self.flush(pool,next(iter(pool)),spill=True)
                self.stats['full_stall'] += self.now-start
            page = pool[key] = Page(a)
            if key in self.spilled:
                old = self.spilled.pop(key)
                reqs = [(b,x,False,None) for b,x,_,_ in writes(a,True,old)]
                self.command(reqs,'reload')
                self.stats['reload_bytes'] += len(reqs)*a.burst
                self.stats['reloads'] += 1
                page.entries = [(i,None) for i in old]
                self.now += ceil(len(old)*a.dim*2,self.m['vtb_width'])
        pool.move_to_end(key)
        page = pool[key]
        self.stats['peak_slots'] = max(self.stats['peak_slots'],len(pool))
        self.stats['occupancy_sum'] += len(pool)
        self.stats['pushes'] += 1
        self.write_free = max(self.write_free,self.now)+ceil(a.dim*2,self.m['vtb_width'])
        self.now = self.write_free+(self.m['shared_delay'] if self.scope=='shared' else 0)
        self.stats['vtb_write_bytes'] += a.dim*2
        page.entries.append((t,value))
        page.dirty.append(t)
        self.active.add((a.stream,*a.shard(t)))
        self.stats['peak_tokens'] = max(self.stats['peak_tokens'],sum(len(p.entries) for p in pool.values()))
        assert len(page.entries)<=self.tokens and len(pool)<=self.slots*self.copies
        if len(page.entries)==self.tokens or a.shard(t)[1]%a.T==a.T-1:
            return self.flush(pool,key,defer=defer)
        return []

    def drain(self):
        for pool in self.pages.values():
            while pool:
                self.flush(pool,next(iter(pool)))
        assert not self.active

    def pending(self,a):
        return {(b,t) for stream,b,t in self.active if stream==a.stream}


def dynamic(m,h,name,initial,steps,g,r,strategy,tile=None,sub=None,features=None,
            commands=None,pu_trace=None,save=None):
    """Causal append, barrier to visibility, then read exactly the current prefix."""
    a = Layout(name,h.dim,h.block,tile or h.tile,initial+steps,h.word,m)
    mode = Mode('temporal',r)
    d = DRAM(m,commands)
    j = Joint(a,h,mode,g,d,pu_trace)
    buffered = strategy!='scatter'
    size = min(a.T,sub or a.T)
    buf = Buffer(d,1,size,features or a.dim)
    if initial:
        buf.command(writes(a,False,range(initial)),'prefill_k')
        if buffered:
            for t in range(initial):
                buf.push((0,0),a,t)
        else:
            # Prefill is already available in token order. B pays for a transpose
            # staging stripe; writes are coalesced only inside that stripe.
            stripe = min(a.block,a.T,max(1,m['baseline_budget']//(a.dim*2))) if not a.token else initial
            for t in range(0,initial,stripe):
                end = min(initial,t+stripe)
                if not a.token:
                    buf.now += 2*ceil((end-t)*a.dim*2,m['vtb_width'])
                buf.command(writes(a,True,range(t,end)),'prefill_v')
    prefill = buf.now
    pre_stats = d.stats.copy()
    key_requests = ceil(2*a.dim,a.burst)*steps
    if initial:
        key_requests += len(writes(a,False,range(initial)))
    lat,ordinary,flush_times = [],[],[]
    joint_read = Counter()
    for t in range(initial,initial+steps):
        begin = buf.now
        snap = d.stats.copy()
        buf.command(writes(a,False,[t]),'append_k')
        flush = []
        before = buf.now
        if buffered:
            flush = buf.push((0,0),a,t,defer=True)
        else:
            buf.command(writes(a,True,[t]),'append_v')
        delayed = bool(flush)
        if delayed and commands is not None:
            commands.append(dict(phase='flush',op='VTB_flush',ps=before*d.pu,
                                 duration_ps=(buf.now-before)*d.pu,bytes=len(flush)*a.burst))
        visible = buf.now
        lat.append(visible-begin)
        if not delayed:
            ordinary.append(lat[-1])
        j.now = visible
        stat = j.read(t+1,buf.pending(a),flush if delayed else None)
        buf.now = j.now
        joint_read.update(stat)
        if delayed:
            flush_times.append(ceil(d.last_write,d.pu)-before)
        if save is not None:
            save.append(dict(layout=name,strategy=strategy,initial=initial,g=g,token=t+1,
                append=visible-begin,flush=int(delayed),flush_span=flush_times[-1] if delayed else 0,
                read=stat['cycles'],joint=buf.now-begin,write_bytes=d.stats['write_bytes']-snap['write_bytes'],
                read_bytes=stat['transferred'],bypass=stat['bypass_bytes'],cumulative=buf.now))
    last = buf.now
    # Decode and final persistence are distinct time intervals. Take the
    # numerator at the same fence as the denominator of the mixed rate.
    s = d.stats-pre_stats
    buf.drain()
    drain_wr = d.stats['write_bytes']-pre_stats['write_bytes']-s['write_bytes']
    demand = joint_read['useful_bytes']
    write_use = steps*h.dim*4
    total_write = d.stats['write_bytes']
    # A prefill tail may flush during decode. Full-run amplification uses all
    # generated + initial tokens, avoiding a false attribution to the last token.
    assert total_write-d.stats['masked_bytes']==(initial+steps)*h.dim*4
    assert last-prefill == sum(lat)+joint_read['cycles']
    pages = (m['banks'] if size>h.block else 1) if buffered else 0
    return dict(layout=name,strategy=strategy,initial=initial,steps=steps,g=g,mode=mode.label,
        lanes=h.lanes,tile=a.T,sub=size,features=features or a.dim,arbitration=m['arbitration'],
        prefill=prefill,prefill_wr=pre_stats['write_bytes'],decode_cycles=last-prefill,
        final_drain=buf.now-last,total=buf.now,read_cycles=joint_read['cycles'],append_cycles=sum(lat),
        ordinary_avg=float(np.mean(ordinary)) if ordinary else None,append_mean=float(np.mean(lat)),
        append_p95=float(np.percentile(lat,95)),append_p99=float(np.percentile(lat,99)),
        flush_avg=float(np.mean(flush_times)) if flush_times else None,flush_count=len(flush_times),
        bypass_bytes=joint_read['bypass_bytes'],read_amp=joint_read['transferred']/demand,
        useful_read=demand,useful_append=write_use,decode_wr_bytes=s['write_bytes'],drain_wr_bytes=drain_wr,
        decode_rd_bytes=s['read_bytes'],
        useful_all_writes=(initial+steps)*h.dim*4,write_amp=total_write/((initial+steps)*h.dim*4),
        mixed_bw=(s['read_bytes']+s['write_bytes'])/max(1,last-prefill),
        v_write_requests=d.stats['WR']-key_requests,v_write_bytes=total_write-key_requests*a.burst,
        v_write_amp=(total_write-key_requests*a.burst)/((initial+steps)*a.dim*2),
        decode_turnarounds=s['turnarounds'],decode_conflicts=s['conflict'],
        rmw_reads=0,transpose_cycles=buf.stats['transpose_cycles'],subflushes=buf.stats['subflushes'],
        prefill_scratch=(2*a.dim*stripe if initial and not buffered and not a.token else 0),
        **a.capacity(initial+steps),**hardware(a,h,mode,
        2*a.dim*size*pages,slots=pages),**d.summary())


def stream_test(m,h,streams,slots,scope,copies,sub,steps):
    d = DRAM(m)
    buf = Buffer(d,slots,sub,h.dim,scope,copies)
    # Independent requests in the same BG. Each stream has a private bank
    # partition, rotating the starting bank to expose local vs shared pressure.
    maps = []
    for i in range(streams):
        a = Layout('D',h.dim,h.block,h.tile,steps,h.word,m,domain=m['stream_partition'],stream=i)
        original = a.shard
        a.shard = lambda t,i=i,fn=original: ((fn(t)[0]+i)%m['banks'],fn(t)[1])
        maps.append(a)
    for t in range(steps):
        for i,a in enumerate(maps):
            buf.push((i,0),a,t)
            if (a.stream,*a.shard(t)) in buf.active:
                # Finite bypass probe of the newest vector.
                buf.now += ceil(2*h.dim,m['vtb_width'])
                buf.stats['bypass'] += 2*h.dim
    buf.drain()
    s = buf.stats
    assert d.stats['write_bytes']-d.stats['masked_bytes']==streams*steps*h.dim*2
    copies_total = copies*slots*(m['banks'] if scope=='local' else 1)
    return dict(streams=streams,slots=slots,scope=scope,copies=copies,sub=sub,steps=steps,
        vtb_bytes=sub*h.dim*2*copies_total,metadata=copies_total*m['tag_bytes'],
        cycles=buf.now,cycles_per_vector=buf.now/(streams*steps),
        occupancy=s['occupancy_sum']/s['pushes']/(slots*copies),**{k:s[k] for k in
        ('spills','reloads','flushes','spill_bytes','reload_bytes','peak_slots','peak_tokens',
         'vtb_read_bytes','vtb_write_bytes','bypass','full_stall')},**d.summary())
