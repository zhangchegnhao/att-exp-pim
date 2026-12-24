"""Per-bank Z port reservations. Z3 stripes successive activation words across slices."""
from collections import Counter
from math import ceil


class ZPorts:
    def __init__(self,s):
        self.s=s
        c=s.cfg.zport
        self.mode=c.get("port_sharing_mode","Z0")
        self.ideal=self.mode=="Z0"
        self.parts=c.get("partition_count",1)
        self.width={k:c.get("bytes_per_"+v+"_port_per_cycle",0) for k,v in [('R','read'),('W','write')]}
        self.calendar={}
        self.trace=[]
        self.c=Counter()

    def slices(self,offset,size):
        a=self.s.a
        assert offset%a==size%a==0
        q,r=divmod(size//a,self.parts)
        for i in range(self.parts):
            amount=a*(q+(i<r))
            if amount:
                yield (offset//a+i)%self.parts,amount

    def reserve(self,b,kind,offset,size,cycle,op,tile,element=-1,probe=False):
        # Z1 and every Z3 slice multiplex one physical R/W port.
        key=kind if self.mode=="Z2" else "RW"
        if not self.ideal:
            for p,n in self.slices(offset,size):
                assert n<=self.width[kind]
                if (b,p,key,cycle) in self.calendar:
                    return False
        if not probe:
            if not self.ideal:
                for p,n in self.slices(offset,size):
                    self.calendar[b,p,key,cycle]=op
            self.c[op]+=size
            if self.s.detail:
                for p,n in self.slices(offset,size):
                    self.trace.append(dict(bank_id=b,operation=op,kind=kind,partition=p,
                        tile_id=tile,element_id=element,span_offset=offset,span_bytes=size,bytes=n,
                        start_cycle=cycle,end_cycle=cycle+int(not self.ideal or op=="down_read")))
        return True

    def local(self,b,t,e,cycle):
        s=self.s
        offset=(b*s.i//s.n+e if s.is_b else e)*s.a
        return self.reserve(b,'W',offset,s.a,cycle,"local_write",t,e)

    def gather(self,t,local,start):
        """One sender per beat. A granted beat reads and fans out in that cycle."""
        s=self.s
        offset=s.tiles[t][0]*s.a
        bus=s.cfg.interconnect['bandwidth_bytes_per_cycle']
        step=bus if self.ideal else min(bus,min(self.width.values())*self.parts)
        step-=step%s.a
        if self.ideal:
            # Unlimited port reference, original packed bus duration, no new latency.
            for sender in s.ids:
                for b in s.ids:
                    k='R' if sender==b else 'W'
                    self.reserve(b,k,sender*s.i//s.n*s.a+offset,local,start,
                                 'broadcast_read' if k=='R' else 'remote_write',t)
            return 0 if s.zero_bus else ceil(local*s.n/bus)
        if s.zero_bus:
            # Remove link serialization while retaining the physical port schedule.
            step=min(self.width.values())*self.parts
        now=start
        for sender in s.ids:
            for lo in range(0,local,step):
                addr=sender*s.i//s.n*s.a+offset+lo
                size=min(step,local-lo)
                jobs=[(b,'R' if b==sender else 'W',addr,size,
                       'broadcast_read' if b==sender else 'remote_write') for b in s.ids]
                while True:
                    blocked=[k for b,k,o,n,op in jobs if not self.reserve(b,k,o,n,now,op,t,probe=True)]
                    if not blocked:
                        break
                    self.c['conflicts']+=1
                    self.c['read_wait']+=blocked.count('R')
                    self.c['write_wait']+=blocked.count('W')
                    now+=1
                for b,k,o,n,op in jobs:
                    assert self.reserve(b,k,o,n,now,op,t)
                now+=1
        self.c["ag_wait"]+=max(0,now-start-ceil(local*s.n/bus))
        return now-start

    def down(self,b,t,e,length,nominal):
        s=self.s
        start=s.now
        rate=b.weights.rate*s.a
        step=rate if self.ideal else min(rate,self.parts*self.width['R'])
        total=length*s.a
        # Down starts after all Z commits. No remaining Z producers in this bank.
        cycles=ceil(total/step)
        if s.detail:
            for j,lo in enumerate(range(0,total,step)):
                assert self.reserve(b.b,'R',lo,min(total-lo,step),start+j,"down_read",t,e)
        else:
            self.c["down_read"]+=total
        self.c["down_wait"]+=cycles-(nominal-start)
        b.weights.free=start+cycles
        return start+cycles

    def metrics(self):
        s=self.s
        c=self.c
        assert c["local_write"]==s.i*s.a and c["down_read"]==s.h*s.i*s.a
        assert c["remote_write"]==(s.n-1)*s.i*s.a*int(s.is_b)
        assert c["broadcast_read"]==s.i*s.a*int(s.is_b)
        capacity=s.banks[0].z.capacity
        return dict(z_organization=self.mode,z_buffer_capacity_bytes=capacity,
            z_buffer_partition_count=self.parts,z_partition_bytes=capacity//self.parts,
            z_buffer_read_port_count=self.parts if not self.ideal else None,
            z_buffer_write_port_count=self.parts if not self.ideal else None,
            z_physical_ports=(2 if self.mode=="Z2" else self.parts) if not self.ideal else None,
            z_buffer_read_bandwidth=self.width['R']*self.parts if not self.ideal else None,
            z_buffer_write_bandwidth=self.width['W']*self.parts if not self.ideal else None,
            z_read_wait_cycles=c['read_wait']+c['down_wait'],z_write_wait_cycles=c['write_wait'],
            z_port_conflict_cycles=c['conflicts'],all_gather_stall_cycles=c['ag_wait'],
            down_operand_stall_cycles=c['down_wait'],z_down_read_bytes=c['down_read'],
            z_local_write_bytes=c['local_write'],z_remote_write_bytes=c['remote_write'],
            z_broadcast_read_bytes=c['broadcast_read'])
