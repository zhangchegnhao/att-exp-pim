import ctypes as C
from pathlib import Path
from .address_mapping import Mapping

KEYS="""accepted issued returned macs weight_supply_stall_cycles input_supply_stall_cycles
z_operand_stall_cycles queue_full_cycles fifo_full_cycles credit_wait_cycles weight_fifo_peak_bytes
allocated_peak_bytes outstanding_request_peak queue_wait_ps act_count pre_count row_hit_count
row_miss_count row_conflict_count refresh_count refresh_stall_cycles shared_io_blocked_cycles
weight_interface_busy_cycles payload logical ibus ipeak chunk barrier denied down_port_busy_cycles
out_of_order gap_ps pairs first_return_ps last_return_ps mac_busy_cycles partial_mac_cycles max_gap_ps last_physical_return_ps first_issue_ps last_issue_ps""".split()
class Backend:
    def __init__(self,kind,*,pu_ps=1000,slots=4,outstanding=4,queue=4,order=0,refresh=True,partial=False,
                 latency=2,ports=1,reorder=False,trace=None):
        if min(slots,outstanding,queue,ports,pu_ps)<1 or latency<0:
            raise ValueError('positive credits and FIFO required, no direct handshake')
        self.kind=kind
        self.opts=dict(pu_ps=pu_ps,slots=slots,outstanding=outstanding,queue=queue,order=order,
                       refresh=refresh,partial=partial,latency=latency,ports=ports,reorder=reorder)
        self.trace=Path(trace) if trace else None
        self.live={}
        self.ptr=None
    def bind(self,s):
        self.sim=s
        self.mapping=Mapping(s.cfg.mapping['layout'],self.opts['order'],s.h,s.i,s.tile_len[0])
        s.input.width=2*s.peak
        s.detail=True
        if s.n!=4 or s.a!=2 or s.cfg.model['weight_bytes']!=2 or s.input.mode not in ('I0','I2','I3') or s.input.mux:
            raise ValueError('V3 requires 4 banks, FP16 operands and independent input path')
        self.open(s.n,s.peak,int(s.input.mode[1]),s.input.bw,s.input.cap,
                  s.zports.parts*s.zports.width['R'] or s.peak*2,s.cfg.input.get('barrier',False))
    def open(self,n=1,lanes=16,mode=0,bw=128,chunk=0,z=128,sync=False):
        root=Path(__file__).resolve().parents[2]
        lib=self.lib=C.CDLL(str(root/'ramulator_bridge/libexpert.so'))
        lib.device.restype=lib.stream_create.restype=C.c_void_p
        dev=None
        self.dc=769
        if self.kind=='ramulator':
            dev=C.c_void_p(lib.device(bytes(root/'third_party/attacc_simulator/ramulator2/attacc_bank.yaml')))
            assert lib.timing(dev,b'tCK_ps')==self.dc
        if self.trace:self.trace.mkdir(parents=True,exist_ok=True)
        o=self.opts
        args=[n,o['pu_ps'],self.dc,lanes,o['slots'],o['outstanding'],o['queue'],o['latency'],o['ports'],o['reorder'],
              mode,bw,chunk,z,sync,o['partial'],o['refresh'],sum((n+15)//16 for a,c,n in self.mapping.dots.values()) if hasattr(self,'mapping') else 2147483647]
        assert 1<=n<=4 and lanes>0
        self.ptr=C.c_void_p(lib.stream_create(dev,(C.c_int*len(args))(*args),bytes(self.trace) if self.trace else b''))
        self.out=(C.c_int*9)()
        self.now=0
        return self
    def start(self,b,dot):
        op,t,e,r,c,n=dot
        a,lo,length=self.mapping.dots[op,r,b]
        assert (lo,length)==(c,n)
        self.submit(b,n,a,['Gate','Up','Down'].index(op),t,e,r,c)
        self.live[b]=(dot,self.sim.now)
    def submit(self,b,n,a=0,op=0,t=0,e=0,r=0,c=0):
        self.lib.stream_start(self.ptr,b,op,t,e,r,c,n,a)
    def step(self,stop):
        mask=self.lib.stream_advance(self.ptr,stop,self.out)
        self.now=self.out[0]
        return mask
    def block(self,ids,start,end):
        for b in ids:self.lib.stream_block(self.ptr,b,start,end)
    def advance(self):
        s=self.sim
        if (not self.live and not s.queue) or s.queue.due_now():return
        stop=s.queue._heap[0][0] if s.queue else s.now+10000000
        mask=self.step(stop)
        if not mask and not s.queue:raise RuntimeError('weight stream watchdog')
        for b in s.ids:
            if not mask>>b&1:continue
            (op,t,e,r,c,n),start=self.live.pop(b)
            first,busy=self.out[2*b+1:2*b+3]
            bank=s.banks[b]
            assert start<=first<self.now
            s.record(b,'MAC',op,t,e,self.now,weight_row=r,col_start=c,col_end=c+n,useful_macs=n,
                     weight_bytes=n*2,output_slot=t%len(bank.outputs) if op=='Down' else -1,
                     request_cycle=start,active_beats=busy)
            s.events[-1].update(start_cycle=first,duration=self.now-first)
            if op=='Down':s.zports.c['down_read']+=2*n
            else:s.input.count['consumed']+=2*n
            s.queue.push(self.now,lambda bank=bank,op=op,t=t,e=e:bank.finish_mac(op,t,e),op)
    def stats(self):
        a=(C.c_longlong*len(KEYS))()
        self.lib.stream_stats(self.ptr,a)
        return dict(zip(KEYS,a))
    def close(self):
        if self.ptr:
            self.lib.stream_close(self.ptr)
            self.ptr=None
    def finish(self):
        s=self.sim
        assert not self.live
        k=self.stats()
        assert k['accepted']==k['issued']==k['returned'] and k['macs']==3*s.i*s.h
        assert k['allocated_peak_bytes']<=32*self.opts['slots']
        assert k['outstanding_request_peak']<=self.opts['outstanding']
        s.input.count.update(payload=k['payload'],logical=k['logical'],busy=k['ibus'],peak=k['ipeak'],
                             wait=k['input_supply_stall_cycles'],barrier=k['barrier'],denied=k['denied'])
        s.zports.c['down_wait']=k['z_operand_stall_cycles']
        self.close()
        return k
