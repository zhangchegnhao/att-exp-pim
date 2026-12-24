"""A common issue scoreboard for three bank-local PUs. No attention math here."""
from collections import Counter
from functools import lru_cache
from .model import Bus, Port, STALLS, ceil


class Phase:
    def __init__(self, hw, mode, g, valid, phase, trace=None, replay=None):
        self.h, self.mode, self.g = hw, mode, g
        self.phase, self.valid = phase, valid
        self.trace, self.replay = trace, replay
        self.s = Counter({k: 0 for k in STALLS})
        self.seg = hw.lanes // mode.parallel
        if not self.seg or hw.lanes % mode.parallel or len(valid) > hw.block or g < 1:
            raise ValueError('invalid workload')
        self.depth = self.seg.bit_length()-1
        self.pipe = hw.mul + self.depth*hw.add + (hw.tap_delay if mode.parallel > 1 else 0)
        self.bus = Bus(hw, self.emit)
        self.rf = Port(hw.rf_width*hw.rf_ports, hw.ideal_ports)
        self.ingress = Port(hw.rf_load, hw.ideal_ports)
        self.read = Port(hw.result_width*hw.result_ports, hw.ideal_ports)
        self.write = Port(hw.result_width*hw.result_ports, hw.ideal_ports)
        self.page = [0]*hw.buffers
        self.awake = {}
        self.partial_ready = {}
        self.retire = []
        self.next_slot = self.t = self.first = self.acc_free = self.end = 0

    def emit(self, kind, at, duration, tag, word=''):
        if self.trace is not None:
            self.trace.append(dict(phase=self.phase, event=kind, cycle=at, duration=duration,
                                   context=tag, word=word))

    def wait(self, deadline, reason, tag):
        if deadline > self.t:
            self.s[reason] += deadline-self.t
            self.emit(reason, self.t, deadline-self.t, tag)
            self.t = deadline

    def issue(self, row, tile, index, offset, live, heads, ready, batch, last, final):
        h, s = self.h, self.s
        tag = (batch, tile, row, offset, heads)
        n = len(heads)
        # Vector of n adjacent heads, banks indexed by head modulo bank count.
        beats = 1 if h.ideal_ports else ceil(n, h.acc_banks)
        assert n <= self.mode.parallel and (h.ideal_ports or n <= beats*h.acc_banks)
        part = index % h.partials
        keys = [(self.dot_slot[row], head % self.mode.r, part) for head in heads]
        chunks = min(index+1, h.partials)
        result_bytes = n*4
        size = n*self.seg*2
        rb = self.rf.beats(size)
        issue0 = self.t
        if s['issues']:
            self.wait(issue0+h.mul_ii-1, 'multiplier', tag)
            self.wait(issue0+h.tree_ii-1, 'reduction', tag)
        self.wait(ready+h.access, 'memory' if s['issues'] else 'fill', tag)
        self.wait(self.context_ready+rb-1+h.access, 'operand', tag)
        self.wait(self.rf.until+rb-1+h.access, 'buffer_read', tag)
        self.wait(self.acc_free-self.pipe, 'buffer_write', tag)
        due = max(self.awake.get(k, 0) for k in keys)
        # A slot reused for a new dot waits for release, not a RAW on that dot.
        self.wait(due-self.pipe, 'raw' if index >= h.partials else 'context', tag)
        # A PV tile starts by loading the previous tile's partial o from its page.
        if self.phase == 'pv' and tile and index == 0:
            prior = max(self.partial_ready[head, row] for head in heads)
            start = max(prior, self.read.until, self.t+self.pipe-h.access-self.read.beats(result_bytes)+1)
            end = self.read.book(start, result_bytes)
            self.wait(end-1+h.access-self.pipe, 'buffer_read', tag)
            self.emit('partial_read', start, end-start, tag)
            s['partial_read_bytes'] += result_bytes
        merges = chunks-1 if last else 0
        # A finite FIFO accepts completed vectors. Reserve a credit before issue.
        if last and len(self.retire) >= h.retire_queue and not h.ideal_ports:
            self.wait(self.retire[-h.retire_queue]-self.pipe-h.feedback-beats+1, 'backpressure', tag)
        mac = self.t
        a = mac+self.pipe
        assert a >= due and a >= self.acc_free
        assert mac-h.access-rb+1 >= self.context_ready
        self.rf.book(mac-h.access-rb+1, size)
        self.emit('rf_read', mac-h.access-rb+1, rb, tag)
        self.emit('mac', mac, 1, tag)
        self.emit('reduction', mac+h.mul, max(1, self.pipe-h.mul), tag)
        self.emit('partial_sum', a, 1, tag)
        self.emit('acc', a, beats, tag)
        if self.replay is not None:
            self.replay.append((row, tile, offset, heads, live, part))
        if not s['issues']:
            self.first = mac
        self.t = mac+1
        self.acc_free = a+beats
        done = self.acc_free-1+h.feedback
        for key in keys:
            self.awake[key] = done
        s['acc_updates'] += n
        s['acc_conflict_beats'] += beats-1
        s['issues'] += 1
        s['macs'] += n*len(live)
        s['delivery'] += size
        s['latch_read'] += self.seg*2
        s['tree_adds'] += n*(self.seg-1)
        if last:
            # Serial fold uses the same physical adder(s) and two source reads.
            for p in range(1, chunks):
                other = [(k[0], k[1], (part+p) % chunks) for k in keys]
                merge = max(done, max(self.awake[k] for k in other), self.acc_free)
                self.emit('merge_update', merge, beats, tag)
                self.acc_free = merge+beats
                done = self.acc_free-1+h.feedback
                s['extra_adds'] += n
                s['merge_service'] += beats
            if merges:
                for head in heads:
                    for p in range(chunks):
                        self.awake[self.dot_slot[row], head % self.mode.r, p] = done
                self.wait(self.acc_free-self.pipe, 'merge', tag)
            write = max(self.write.until, done)
            finish = self.write.book(write, result_bytes)-1+h.access
            if len(self.retire) >= h.retire_queue and not h.ideal_ports:
                assert done >= self.retire[-h.retire_queue]
            s['write_wait'] += write-done
            self.retire.append(finish)
            self.end = max(self.end, finish)
            if not final:
                for head in heads:
                    self.partial_ready[head, row] = finish
                s['partial_write_bytes'] += result_bytes
            event = ('score_write' if self.phase == 'qk' else 'output_write') if final else 'partial_write'
            self.emit(event, write, self.write.beats(result_bytes), tag)
        return mac

    def run(self):
        h, s, m = self.h, self.s, self.mode
        qk = self.phase == 'qk'
        valid = [i for i, v in enumerate(self.valid) if v]
        if not valid:
            return s
        # Tile-major PV, token-major QK. Never assume a resident V block.
        tiles = [0] if qk else sorted({i//h.tile for i in valid})
        rows = valid if qk else range(h.dim)
        word = h.word//2
        span = max(self.seg, word)
        if span % min(self.seg, word):
            raise ValueError('word and segment widths must nest')
        for batch, base in enumerate(range(0, self.g, m.r)):
            heads = tuple(range(base, min(self.g, base+m.r)))
            visits = [heads] if m.pu == 'spatial' else [(i,) for i in heads]
            page = batch % h.buffers
            begin = max(self.page[page], self.ingress.until)
            size = len(heads)*(h.dim if qk else h.block)*2
            self.context_ready = 0 if h.warm else self.ingress.book(begin, size)-1+h.access
            self.emit('allocate', begin, 1, (page, heads))
            if not h.warm:
                self.emit('load_rf', begin, self.ingress.beats(size), (page, heads))
            for ti, tile in enumerate(tiles):
                boundary = tile*h.tile
                live = range(h.dim) if qk else [i-boundary for i in valid if i//h.tile == tile]
                # One row descriptor per physical word or multiword assembly.
                groups = []
                index = 0
                for lo in range(0, max(live)+1, span):
                    parts = []
                    for off in range(lo, lo+span, self.seg):
                        enabled = tuple(i for i in live if off <= i < off+self.seg)
                        if enabled:
                            parts.append((index, off, enabled))
                            index += 1
                    words = [(off, sum(off <= i < off+word for i in live))
                             for off in range(lo, lo+span, word)]
                    if parts:
                        groups.append((parts, [(o, n) for o, n in words if n]))
                for pos in range(0, len(rows), h.dots):
                    dots = rows[pos:pos+h.dots]
                    self.dot_slot = {row: i for i, row in enumerate(dots)}
                    for parts, words in groups:
                        # Pin one word per independent dot through its last use.
                        # Wider vectors stream words into an assembly register.
                        wave = h.latch if span == word else 1
                        for k in range(0, len(dots), wave):
                            jobs = []
                            for row in dots[k:k+wave]:
                                for off, count in words:
                                    slot = self.next_slot % h.latch
                                    self.next_slot += 1
                                    ready = self.bus.fetch(slot, count, (batch, tile, row, off))
                                    if span > word:
                                        self.bus.free[slot] = ready+1
                                jobs.append((row, slot, ready))
                            for idx, off, enabled in parts:
                                for row, slot, ready in jobs:
                                    for visit in visits:
                                        mac = self.issue(row, ti, idx, boundary+off, enabled, visit,
                                                         ready, batch, idx == index-1, ti == len(tiles)-1)
                                    if span == word:
                                        self.bus.free[slot] = mac+1
                                    else:
                                        # One assembly vector, held until the last head consumes it.
                                        self.bus.free = [max(t, mac+1) for t in self.bus.free]
            self.page[page] = self.end
            self.emit('release', self.end, 1, (page, heads))
        self.wait(self.end, 'drain', ())
        assert self.write.traffic == 4*self.g*(len(valid) if qk else len(tiles)*h.dim)
        assert self.bus.last <= self.t and self.acc_free <= self.t and self.write.until <= self.t
        s.update(cycles=self.t, words=len(self.bus.sent), useful=self.bus.bytes,
                 transferred=len(self.bus.sent)*h.word, fifo_wait=self.bus.blocked,
                 rf_bytes=self.rf.traffic, ingress_bytes=self.ingress.traffic,
                 result_bytes=self.write.traffic+self.read.traffic,
                 issue_span=self.t-s['drain']-self.first, warmup=self.first,
                 tail_slots=s['issues']*h.lanes-s['macs'])
        assert s['issues']+sum(s[k] for k in STALLS) == self.t
        assert s['macs'] == len(valid)*h.dim*self.g
        assert s['useful'] == len(valid)*h.dim*ceil(self.g, m.r)*2
        assert s['partial_read_bytes'] == s['partial_write_bytes']
        assert s['transferred'] <= h.bw*self.t and s['macs'] <= h.lanes*self.t
        return s


@lru_cache(maxsize=4096)
def block(hw, mode, g, n):
    mask = (True,)*n
    return tuple(Phase(hw, mode, g, mask, phase).run() for phase in ('qk', 'pv'))


def measure(hw, mode, g, length, *, cached=True):
    """Block boundaries are explicit drained barriers. Reuse exact event summaries."""
    if length < 1:
        raise ValueError('positive length required')
    totals = [Counter(), Counter()]
    sizes = [min(hw.block, length-i) for i in range(0, length, hw.block)]
    for n, repeats in Counter(sizes).items() if cached else [(x, 1) for x in sizes]:
        results = (block if cached else block.__wrapped__)(hw, mode, g, n)
        for total, result in zip(totals, results):
            total.update({k: v*repeats for k, v in result.items()})
    q, v = totals
    s = q+v
    cycles = s['cycles']
    assert cycles == sum(s[k] for k in STALLS)+s['issues']
    compute = ceil(s['macs'], hw.lanes)
    memory = ceil(s['transferred'], hw.bw)
    assert cycles >= max(compute, memory)
    return dict(qk_cycles=q['cycles'], pv_cycles=v['cycles'], total_cycles=cycles,
                qk_macs=q['macs'], pv_macs=v['macs'], macs=s['macs'], blocks=len(sizes),
                compute_lb=compute, memory_lb=memory, lower_bound=max(compute, memory),
                useful_kv_bytes=s['useful'], transferred_kv_bytes=s['transferred'],
                kv_words=s['words'], kv_reuse=s['macs']*2/s['useful'],
                operand_delivery_bytes=s['delivery'], latch_read_bytes=s['latch_read'],
                query_rf_bytes=q['rf_bytes'], weight_rf_bytes=v['rf_bytes'],
                ingress_bytes=s['ingress_bytes'], accumulator_bytes=8*s['acc_updates']+12*s['extra_adds'],
                score_bytes=q['result_bytes'], output_bytes=v['result_bytes'],
                partial_reads=v['partial_read_bytes'], partial_writes=v['partial_write_bytes'],
                partial_capacity=4*hw.dim*min(mode.r,g) if v['partial_read_bytes'] else 0,
                extra_adds=s['extra_adds'], merge_service=s['merge_service'],
                acc_updates=s['acc_updates'], tree_adds=s['tree_adds'], write_wait=s['write_wait'],
                acc_conflict_beats=s['acc_conflict_beats'], fifo_wait=s['fifo_wait'],
                issues=s['issues'], issue_span=s['issue_span'], warmup=s['warmup'],
                issue_rate=s['issues']/cycles, throughput=s['macs']/cycles,
                utilization=s['macs']/(cycles*hw.lanes), tail_slots=s['tail_slots'],
                issued_lane_util=s['macs']/(s['issues']*hw.lanes), raw_ratio=s['raw']/cycles,
                **{k:s[k] for k in STALLS})
