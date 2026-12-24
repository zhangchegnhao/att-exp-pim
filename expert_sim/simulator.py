"""One token. Only completions and readiness changes advance simulated time."""
from collections import Counter, deque
from dataclasses import asdict, dataclass
from math import ceil

from .config import ExpertConfig
from .mapping import make_mapping, tile_ranges
from .buffer_ports import ZPorts
from .input_supply import InputSupply
from .resources import BufferState, EventQueue, WeightInterface


@dataclass
class SimulationResult:
    experiment_id: str
    metrics: dict
    events: list
    buffers: list
    communication: list
    config: dict


class Deadlock(RuntimeError):
    pass


class Bank:
    def __init__(self, sim, mapping, skew):
        c = sim.cfg
        self.sim, self.b, self.mapping = sim, mapping.bank_id, mapping
        self.skew = skew
        self.weights = WeightInterface(sim.peak, c.memory["effective_weight_bandwidth_bytes_per_cycle"],
                                       c.model["weight_bytes"])
        self.fau = {op: [0] * c.fau[op.lower()+"_units"] for op in ("SiLU", "MUL")}
        self.ready = {"SiLU": deque(), "MUL": deque()}
        self.silu, self.up, self.mul = set(), set(), set()
        # One MAC result latch. Bypass into MUL, spill into temp or hold the MAC.
        self.pending_up = None
        self.s_peak = self.bg_free = self.pos = self.down = 0
        self.wait = Counter()
        self.slot_wait = Counter()
        self.reason = None
        self.a = c.model["activation_bytes"]
        self.z_len = mapping.down_cols[1] - mapping.down_cols[0]
        self.storage = {}
        for name in ("input", "activation_temp", "z"):
            self.storage[name] = BufferState(self.b, name, c.buffer[name+"_bytes"])
        self.temp, self.z = self.storage["activation_temp"], self.storage["z"]
        slots = c.buffer["output_buffer_count"] if c.pipeline["output_ping_pong"] else 1
        self.outputs = []
        for j in range(slots):
            name = f"output_{j}"
            self.storage[name] = BufferState(self.b, name, c.buffer["output_buffer_bytes_each"])
            self.outputs.append(self.storage[name])
        self.plan = [(op,t,e) for t,(lo,hi) in enumerate(sim.tiles)
                     for op in ("Gate","Up") for e in range(lo,hi)]
        self.count = Counter()
        self.busy = False
        self.paused_until = self.pause_pos = 0

    def slot(self, tile):
        return self.outputs[tile % len(self.outputs)]

    def mul_ready(self, t, e):
        if e in self.silu and e in self.up:
            self.ready["MUL"].append((t,e,self.sim.now))

    def finish_fau(self, op, t, e):
        s = self.sim
        self.count[op,t] += 1
        if op == "SiLU":
            self.temp.commit(self.a, s.now, "silu_ready")
            self.silu.add(e)
            self.s_peak = max(self.s_peak, len(self.silu)*self.a)
            self.mul_ready(t,e)
        else:
            self.z.commit(self.a, s.now, "z_local_ready")
            self.mul.add(e)
            if self.count[op,t] == s.tile_len[t]:
                s.z_ready(self.b,t)

    def issue_fau(self, op):
        s, q = self.sim, self.ready[op]
        f = s.cfg.fau
        key = op.lower()
        while q:
            t,e,ready = q[0]
            if not s.async_fau:
                source = "Gate" if op == "SiLU" else "Up"
                if self.count[source,t] != s.tile_len[t]:
                    break
            units = self.fau[op]
            u = min(range(len(units)), key=units.__getitem__)
            if units[u] > s.now:
                s.queue.push(units[u], lambda: None, "issue slot")
                break
            if op == "MUL" and self.z.available < self.a:
                break
            if op=="MUL" and not s.zports.local(self.b,t,e,s.now+f["mul_latency_cycles"]):
                # No unbounded write queue. Retry issue when the result can land.
                s.zports.c["write_wait"]+=1
                s.zports.c["conflicts"]+=1
                s.queue.push(s.now+1,lambda:None,"retry MUL")
                break
            q.popleft()
            units[u] = s.now + f[key+"_initiation_interval"]
            if op == "SiLU":
                self.temp.release(self.a,s.now,"gate_consumed")
                self.temp.reserve(self.a,s.now,"reserve_silu")
            else:
                self.silu.remove(e)
                self.up.remove(e)
                bypass = self.pending_up == e
                if bypass:
                    self.pending_up = None
                self.temp.release(self.a if bypass else 2*self.a,s.now,
                                  "mul_up_bypass" if bypass else "mul_both_consumed")
                self.z.reserve(self.a,s.now,"reserve_z")
            end = s.now + f[key+"_latency_cycles"]
            s.record(self.b,op,op,t,e,end,unit=u,ready_cycle=ready)
            commit=end+int(op=="MUL" and not s.zports.ideal)
            s.queue.push(commit,lambda t=t,e=e: self.finish_fau(op,t,e),op)

    def finish_mac(self, op, t, e):
        s = self.sim
        self.busy = False
        self.count[op,t] += 1
        if op == "Gate":
            self.temp.commit(self.a,s.now,"gate_ready")
            self.ready["SiLU"].append((t,e,s.now))
        elif op == "Up":
            self.up.add(e)
            if s.async_fau:
                self.pending_up = e
            else:
                self.temp.commit(self.a,s.now,"up_ready")
            self.mul_ready(t,e)
            if self.pos == len(self.plan):
                s.input.release(self)
        else:
            self.slot(t).commit(s.partial,s.now,"down_row_ready")
            if self.down == s.rows:
                self.z.release(self.z_len*self.a,s.now,"last_down_read")
            if self.down == s.out_tiles[t][1]:
                s.output_ready(self.b,t)

    def next_dot(self):
        s = self.sim
        if self.pos < len(self.plan):
            op,t,e = self.plan[self.pos]
            if not s.async_fau:
                if op == "Up" and self.count["SiLU",t] < s.tile_len[t]:
                    return "dependency"
                if op == "Gate" and t and self.count["MUL",t-1] < s.tile_len[t-1]:
                    return "dependency"
            if op == "Gate" or not s.async_fau:
                if self.temp.available < self.a:
                    return "activation"
                self.temp.reserve(self.a,s.now,"reserve_"+op)
            self.pos += 1
            return op,t,e,self.mapping.gate_rows[0]+e,0,s.h
        if self.z.occupied < self.z_len*self.a:
            return "dependency"
        e = self.down
        t = e // s.cfg.mapping["down_output_tile_size"]
        lo,hi = s.out_tiles[t]
        if e == lo:
            buf = self.slot(t)
            if buf.occupied or buf.reserved:
                return "output"
            buf.reserve((hi-lo)*s.partial,s.now,f"reserve_tile_{t}")
        self.down += 1
        return "Down",t,e,self.mapping.down_rows[0]+e,self.mapping.down_cols[0],self.z_len

    def dispatch(self, blocked):
        s = self.sim
        self.reason = None
        self.issue_fau("MUL")
        self.issue_fau("SiLU")
        if self.pending_up is not None and self.temp.available >= self.a:
            self.temp.allocate(self.a,s.now,"up_spill")
            self.pending_up = None
        if self.busy or self.down == s.rows or not s.has_input or s.now < self.skew:
            return
        if self.pending_up is not None:
            self.reason = "activation"
            return
        if blocked:
            self.reason = "shared"
            return
        period=s.cfg.input.get("pause_period_dots",0)
        if period and self.b==s.n-1 and 0<self.pos<len(self.plan) and self.pos%period==0 and self.pos!=self.pause_pos:
            self.pause_pos=self.pos
            self.paused_until=s.now+s.cfg.input["pause_cycles"]
            s.queue.push(self.paused_until,lambda:None,"artificial pause")
        if s.now<self.paused_until:
            self.reason="pause"
            return
        dot = self.next_dot()
        if isinstance(dot,str):
            self.reason = dot
            return
        op,t,e,row,col,length = dot
        self.busy = True
        if s.memory is not None:
            s.memory.start(self.b,dot)
            return
        if op!="Down" and s.input.shared:
            self.beats=0
            s.input.request(self,dot)
            return
        end = self.weights.request(s.now,length)
        if op!="Down":
            s.input.log_mac(self,dot,0,length*s.a,s.now,end,s.now)
        else:
            end=s.zports.down(self,t,e,length,end)
        s.record(self.b,"MAC",op,t,e,end,weight_row=row,col_start=col,col_end=col+length,
                 useful_macs=length,weight_bytes=length*self.weights.word,
                 output_slot=t%len(self.outputs) if op=="Down" else -1)
        s.queue.push(end,lambda: self.finish_mac(op,t,e),op)


class ExpertSimulator:
    def __init__(self, config, *, experiment_id="single", overrides=None, zero_bus=False, detail=False, memory=None):
        self.memory=memory
        self.detail=detail
        data = asdict(config)
        for name,value in (overrides or {}).items():
            section, key = name.split(".")
            if section not in data or key not in data[section]:
                raise ValueError(name)
            data[section][key] = value
        c = self.cfg = ExpertConfig(**data)
        c.validate()
        self.experiment_id, self.zero_bus = experiment_id, zero_bus
        self.queue = EventQueue()
        self.events, self.comms = [], []
        self.n = c.architecture["banks_per_expert"]
        self.h, self.i = c.model["hidden_size"], c.model["intermediate_size"]
        self.a, self.out = c.model["activation_bytes"], c.model["output_bytes"]
        self.is_b = c.mapping["layout"].upper() == "B"
        self.partial = self.out if self.is_b else c.model["accumulation_bytes"]
        self.peak = c.mac["lanes"]*c.mac["macs_per_lane_per_cycle"]
        self.async_fau = c.pipeline["asynchronous_fau"]
        self.independent = c.simulation["independent_compute_communication"]
        size = c.mapping["gate_up_tile_size"] if c.pipeline["tile_fusion"] else self.i//self.n
        self.tiles = tile_ranges(self.i//self.n,size)
        self.tile_len = [hi-lo for lo,hi in self.tiles]
        self.rows = self.h//self.n if self.is_b else self.h
        self.out_tiles = tile_ranges(self.rows,c.mapping["down_output_tile_size"])
        group = c.interconnect["all_gather_group_tiles"] if c.pipeline["incremental_all_gather"] else len(self.tiles)
        self.groups = tile_ranges(len(self.tiles),group)
        self.group_of = {t:j for j,(l,r) in enumerate(self.groups) for t in range(l,r)}
        self.progress = Counter()
        self.ids = list(range(self.n))
        skew = c.simulation["bank_start_skew_cycles"]
        if type(skew) is int:
            skew = [b*skew for b in self.ids]
        maps = make_mapping(self.h,self.i,self.n,c.mapping["layout"])
        self.banks = [Bank(self,m,skew[m.bank_id]) for m in maps]
        self.input=InputSupply(self)
        self.zports=ZPorts(self)
        if memory is not None:
            memory.bind(self)
        self.pending = deque()
        self.busy = self.reducing = False
        self.delivered = set()
        self.has_input = c.simulation["input_preloaded"]
        if not self.is_b:
            # One BG receive buffer for all remote FP32 partials of a tile.
            self.scratch = BufferState(-1,"reduction_rx",(self.n-1)*min(self.rows,c.mapping["down_output_tile_size"])*self.partial)
        for b in self.banks:
            self.queue.push(b.skew,lambda:None,"bank start")
            if self.input.shared and b.b:
                continue
            buf = self.input.store if self.input.shared else b.storage["input"]
            if self.has_input:
                buf.allocate(self.h*self.a,0,"preload")
            else:
                buf.reserve(self.h*self.a,0,"input_reserved")

        if not self.has_input:
            self.send("input_broadcast",-1,[-1],[-2] if self.input.shared else self.ids,self.h*self.a,1 if self.input.shared else self.n,self.input_done)

    @property
    def now(self):
        return self.queue.now

    def record(self,b,res,op,t,e,end,**extra):
        self.events.append(dict(experiment_id=self.experiment_id,bank_id=b,resource=res,
                                operation=op,tile_id=t,element_id=e,start_cycle=self.now,
                                end_cycle=end,duration=end-self.now,**extra))

    def input_done(self):
        stores=self.input.buffers if self.input.shared else [b.storage["input"] for b in self.banks]
        for buf in stores:
            buf.commit(self.h*self.a,self.now,"input_received")
        self.has_input = True

    def send(self,op,t,src,dst,payload,fanout,finish):
        self.pending.append((op,t,src,dst,payload,fanout,finish,self.now))

    def arbitrate(self):
        if self.busy or not self.pending:
            return
        if not self.independent and any(b.busy for b in self.banks):
            return
        for j,job in enumerate(self.pending):
            if job[0] != "reduction_input" or not self.reducing:
                break
        else:
            return
        del self.pending[j]
        op,t,src,dst,size,fanout,finish,ready = job
        link = self.cfg.interconnect
        setup = link["setup_cycles"] + len(src)*link["arbitration_cycles_per_sender"]
        duration = 0 if self.zero_bus else setup+ceil(size/link["bandwidth_bytes_per_cycle"])
        if op=="all_gather":
            head=0 if self.zero_bus else setup
            duration=head+self.zports.gather(t,size//self.n,self.now+head)
        end = self.now+duration
        if op == "reduction_input":
            self.scratch.reserve(size,self.now,"reserve_partials")
        for i in set(src+dst)-{-1,-2}:
            assert self.banks[i].bg_free <= self.now
            self.banks[i].bg_free = end
        if self.memory is not None:
            self.memory.block(set(src+dst)-{-1,-2},self.now+setup,end)
        self.busy = True
        self.record(-1,"BG",op,t,-1,end)
        self.comms.append(dict(experiment_id=self.experiment_id,operation=op,tile_id=t,
                               sender=",".join(map(str,src)),receivers=",".join(map(str,dst)),
                               payload_bytes=size,logical_bytes=size*fanout,ready_cycle=ready,
                               start_cycle=self.now,end_cycle=end,duration=duration,
                               overhead_cycles=0 if self.zero_bus else setup))

        def complete():
            self.busy = False
            finish()
        self.queue.push(end,complete,op)

    def z_ready(self,b,t):
        if not self.is_b:
            return
        group = self.group_of[t]
        lo,hi = self.groups[group]
        self.progress["z",group] += 1
        if self.progress["z",group] == self.n*(hi-lo):
            local = sum(self.tile_len[lo:hi])*self.a
            remote = local*(self.n-1)
            for bank in self.banks:
                bank.z.reserve(remote,self.now,"reserve_gather")
            def receive():
                for bank in self.banks:
                    bank.z.commit(remote,self.now,"gather_received")
            self.send("all_gather",lo,self.ids,self.ids,local*self.n,self.n-1,receive)

    def output_ready(self,b,t):
        self.progress["y",t] += 1
        if self.progress["y",t] != self.n:
            return
        lo,hi = self.out_tiles[t]
        rows = hi-lo
        if self.is_b:
            self.collect(t,rows,self.ids)
        else:
            self.send("reduction_input",t,self.ids[1:],[0],rows*(self.n-1)*self.partial,1,
                      lambda: self.reduce(t,rows))

    def reduce(self,t,rows):
        assert not self.reducing
        self.reducing = True
        adds = rows*(self.n-1)
        self.scratch.commit(adds*self.partial,self.now,"partials_received")
        for b in self.banks[1:]:
            b.slot(t).release(rows*self.partial,self.now,"remote_sent")
        r = self.cfg.reduction
        # Successive vectors depend on the preceding vector's FP32 sum.
        end = self.now+(self.n-1)*(ceil(rows/r["adders"])-1+r["latency_cycles"])
        self.record(0,"Reducer","reduce_output_tile",t,-1,end,useful_adds=adds)
        def reduced():
            self.reducing = False
            self.scratch.release(adds*self.partial,self.now,"reduced")
            root = self.banks[0].slot(t)
            root.release(rows*self.partial,self.now,"root_partial_consumed")
            root.allocate(rows*self.out,self.now,"reduced_result")
            self.collect(t,rows,[0])
        self.queue.push(end,reduced,"reduce")

    def collect(self,t,rows,src):
        def complete():
            for b in src:
                self.banks[b].slot(t).release(rows*self.out,self.now,"sent")
            assert t not in self.delivered
            self.delivered.add(t)
        self.send("output_collection",t,src,[-1],rows*self.out*len(src),1,complete)

    def run(self):
        last = 0
        while self.queue:
            self.queue.advance()
            for b in self.banks:
                if b.reason:
                    b.wait[b.reason] += self.now-last
                    if b.reason == "output":
                        tile = b.down // self.cfg.mapping["down_output_tile_size"]
                        b.slot_wait[b.slot(tile).name] += self.now-last
            last = self.now
            self.arbitrate()
            blocked = not self.independent and (self.busy or bool(self.pending))
            for bank in self.banks:
                bank.dispatch(blocked)
            if self.memory is not None:
                self.memory.advance()
            elif self.input.shared:
                # A zero-duration BG completion at this timestamp must drain
                # before servicing this cycle's input transactions once.
                if not self.queue.due_now():
                    self.input.tick()
        self.events.sort(key=lambda e:e['start_cycle'])
        states = self.input.buffers + [buf for b in self.banks for buf in b.storage.values()]
        if not self.is_b:
            states.append(self.scratch)
        if len(self.delivered) != len(self.out_tiles) or self.pending or self.busy or self.reducing:
            raise Deadlock(f"deadlock at {self.now}, waits: {[b.reason for b in self.banks]}")
        assert all(not (buf.occupied or buf.reserved) for buf in states)
        assert all(len(b.mul) == self.i//self.n and not b.busy and not b.up and not b.silu for b in self.banks)
        trace = [dict(experiment_id=self.experiment_id,**row) for buf in states for row in buf.trace]
        trace.sort(key=lambda row: row["cycle"])
        from .metrics import summarize
        extra=self.memory.finish() if self.memory is not None else {}
        metrics = summarize(self,states)
        metrics.update(extra)
        if not self.zero_bus and self.memory is None:
            cf = ExpertSimulator(self.cfg,experiment_id=self.experiment_id+"_zero_bus",zero_bus=True).run()
            metrics["zero_bus_cycles"] = cf.metrics["total_cycles"]
            metrics["exposed_communication_cycles"] = self.now - metrics["zero_bus_cycles"]
        return SimulationResult(self.experiment_id,metrics,self.events,trace,self.comms,asdict(self.cfg))
