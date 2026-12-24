"""In-order, per-beat Gate/Up operand service driven by the existing event heap."""
from collections import defaultdict, Counter
from .resources import BufferState


class InputSupply:
    def __init__(self,s):
        self.s=s
        self.allowed=0
        c=s.cfg.input
        self.mode=c.get("organization","I0")
        self.shared=self.mode!="I0"
        self.mux=c.get("path")=="shared"
        self.cap=c.get("local_chunk_bytes",0) if self.mode=="I3" else 0
        self.width=s.banks[0].weights.rate*s.a
        self.bw=c.get("broadcast_bandwidth_bytes_per_cycle",0)
        if self.mode=="I1":
            self.bw=self.width*s.n
        if self.mux:
            self.bw=min(self.bw,s.cfg.interconnect["bandwidth_bytes_per_cycle"])
        self.length=s.h*s.a
        self.access,self.network=[],[]
        self.live={}
        self.last={}
        self.count=Counter()
        self.buffers=[]
        if self.shared:
            self.store=BufferState(-1,"shared_input",c["shared_capacity_bytes"])
            self.buffers.append(self.store)
            for b in s.banks:
                del b.storage["input"]
                if self.cap:
                    b.storage["chunk"]=BufferState(b.b,"chunk",self.cap)
        self.remaining=s.n

    def release(self,b):
        self.remaining-=1
        if not self.shared:
            b.storage["input"].release(self.length,self.s.now,"input_done")
        elif not self.remaining:
            self.store.release(self.length,self.s.now,"input_done")

    def request(self,b,dot):
        s=self.s
        op,t,e,row,col,length=dot
        assert length==s.h and self.store.occupied>=self.length
        self.live[b.b]=[b,dot,0,0,s.now]
        self.last[b.b]=None

    def log_mac(self,b,dot,lo,num,now,end,ready):
        op,t,e,row,col,length=dot
        if self.s.detail:
            self.access.append(dict(bank_id=b.b,operation=op,tile_id=t,element_id=e,weight_row=row,
                col_start=lo//self.s.a,col_end=(lo+num)//self.s.a,offset_bytes=lo,bytes=num,
                ready_cycle=ready,start_cycle=now,end_cycle=end))
        self.count['consumed']+=num

    def consume(self,j,num,ready):
        b,dot,lo,filled,requested=self.live[j]
        s=self.s
        assert 0<num<=self.width and lo+num<=self.length and ready<=s.now
        if self.cap:
            assert lo+num<=filled
            b.storage["chunk"].release(num,s.now,"consume")
        self.log_mac(b,dot,lo,num,s.now,s.now+1,ready)
        b.beats+=1
        if not lo:
            b.first_beat=s.now
        self.live[j][2]+=num
        if lo+num==self.length:
            del self.live[j]
            op,t,e,row,col,length=dot
            end=s.now+1
            nominal=b.weights.request(requested,length)-requested
            b.weights.free=end
            self.count["wait"]+=end-requested-nominal
            s.record(j,"MAC",op,t,e,end,weight_row=row,col_start=0,col_end=length,
                     useful_macs=length,weight_bytes=length*b.weights.word,output_slot=-1,
                     request_cycle=requested,active_beats=b.beats)
            ev=s.events[-1]
            ev.update(start_cycle=b.first_beat,duration=end-b.first_beat)
            s.queue.push(end,lambda:b.finish_mac(op,t,e),op)

    def tick(self):
        s=self.s
        if not self.live:
            return
        now=s.now
        c=s.cfg.input
        barrier=c["barrier"]
        # A barrier applies at dot boundaries, not repeatedly to a partially served dot.
        if barrier and len(self.live)==s.n:
            pos=min(b.pos for b in s.banks)
            if pos>self.allowed:
                self.count["barrier"]+=sum(now-v[4] for v in self.live.values() if v[0].pos==pos)
                self.allowed=pos
        groups=defaultdict(list)
        for j in list(self.live):
            b,dot,lo,filled,_=self.live[j]
            if barrier and b.pos>getattr(self,"allowed",0):
                continue
            if self.cap:
                # Only previously delivered bytes may feed the MAC. Space released
                # by this read is reusable for an end-of-cycle FIFO write.
                if filled>lo:
                    self.consume(j,min(self.width,filled-lo),now)
                if filled==self.length:
                    continue
                off=filled
                free=b.storage['chunk'].available
                size=min(self.length-off,self.bw,self.cap)
                if free<size:
                    self.count["full"]+=1
                    continue
            else:
                off=lo
                size=min(self.width,self.length-lo,self.bw)
            if j not in self.last or self.last[j] is None:
                self.last[j]=now
            groups[off,size].append(j)
        budget=0 if self.mux and s.busy else self.bw
        ntransfers=0
        for (off,size),ids in sorted(groups.items(),key=lambda item:min((self.last[j],j) for j in item[1])):
            if size>budget:
                self.count['denied']+=len(ids)
                continue
            budget-=size
            ntransfers+=1
            self.count['payload']+=size
            self.count['logical']+=size*len(ids)
            if s.detail:
                self.network.append(dict(start_cycle=now,end_cycle=now+1,offset_bytes=off,bytes=size,
                    receivers=",".join(map(str,ids)),requests=",".join(str(self.last[j]) for j in ids),
                    logical_bytes=size*len(ids),ready_cycle=now+int(bool(self.cap))))
            for j in ids:
                self.last[j]=None
                if self.cap:
                    b=self.live[j][0]
                    buf=b.storage['chunk']
                    buf.reserve(size,now,'fetch')
                    def arrive(j=j,buf=buf,size=size,off=off):
                        assert self.live[j][3]==off
                        buf.commit(size,s.now,"arrival")
                        self.live[j][3]+=size
                    s.queue.push(now+1,arrive,'input FIFO')
                else:
                    self.consume(j,size,now)
        if ntransfers:
            self.count['busy']+=1
            self.count['peak']=max(self.count['peak'],self.bw-budget)
        if self.live and (not barrier or any(v[0].pos<=getattr(self,'allowed',0) for v in self.live.values())):
            s.queue.push(now+1,lambda:None,"input tick")

    def metrics(self):
        s=self.s
        c=self.count
        assert not self.live and c['consumed']==2*s.h*s.i*s.a
        assert not self.shared or c['logical']==c['consumed']
        shared=self.store.capacity if self.shared else 0
        private=0 if self.shared else s.n*s.banks[0].storage['input'].capacity
        return dict(private_input_storage_bytes=private,shared_input_storage_bytes=shared,
            local_chunk_storage_bytes=self.cap*s.n,total_input_storage_bytes=shared+private+self.cap*s.n,
            input_operand_consumed_bytes=c['consumed'],input_buffer_read_bytes=c['payload'] if self.shared else c['consumed'],
            input_network_payload_bytes=c['payload'],input_logical_delivery_bytes=c['logical'],
            input_broadcast_merge_ratio=1-c['payload']/c['logical'] if self.shared else 0,
            input_initial_load_bytes=0 if s.cfg.simulation["input_preloaded"] else self.length,
            input_network_busy_cycles=c['busy'],input_wait_cycles=c['wait'],input_buffer_stall_cycles=c['full'],
            input_arbitration_denied_cycles=c['denied'],input_barrier_wait_cycles=c['barrier'],
            input_network_bw=self.bw if self.shared else 0,input_peak_service_bytes=c['peak'],
            input_path=s.cfg.input.get("path","independent"),input_chunk_per_bank=self.cap,
            input_private_read_width=self.width if not self.shared else 0,
            input_chunk_peak=max((b.storage['chunk'].peak_allocated for b in s.banks if 'chunk' in b.storage),default=0))
