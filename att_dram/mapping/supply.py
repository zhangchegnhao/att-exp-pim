"""One rank. Every return domain shares a command stream and a rolling FAW window."""
from collections import Counter,deque
from itertools import product
from att_dram.memory.timing import DRAM
from att_dram.memory.checks import replay
from att_dram.microarchitecture.model import ceil
from experiments.common import write_csv


class Supply(DRAM):
    def __init__(self,s,hw,trace=None):
        super().__init__(dict(s['memory'],banks=16,link=hw['link']),trace)
        self.scope=hw['supply']
        self.split=self.scope!='S0' or hw.get('short_timing',False)
        self.stride={'S0':16,'S1':4,'S2':1}[self.scope]
        self.paths=[0]*(16//self.stride)
        self.rank_read=self.rank_write=self.rank_act=0
        self.bg_read=[0]*4
        self.bg_write=[0]*4
        self.bg_act=[0]*4
        self.loads=Counter()
        self.barrier=0

    def prepare(self,b,off,arrival):
        if not self.split:
            return super().prepare(b,off,arrival)
        g=b//4
        self.nextact=max(self.rank_act,self.bg_act[g])
        result=super().prepare(b,off,arrival)
        if result!='hit':
            self.rank_act=self.lastact+max(2,self.m['nRRDS'])
            self.bg_act[g]=self.lastact+self.m['nRRDL']
        return result

    def transact(self,b,off,write=False,earliest=0,mask=None,prepared=None):
        k=b//self.stride
        g=b//4
        m=self.m
        self.link=self.paths[k]
        self._bank,self._wr=b,write
        if self.split:
            self.read=max(self.rank_read,self.bg_read[g])
            self.write=max(self.rank_write,self.bg_write[g])
        self.deadline=ceil(earliest,self.ck)
        if len(self.inflight)==self.limit:
            self.deadline=max(self.deadline,ceil(self.inflight[0],self.ck))
        out=super().transact(b,off,write,earliest,mask,prepared)
        if self.split:
            t=(out-self.service)//self.ck-m['nBL']-m['nCWL' if write else 'nCL']
            short=max(m['nBL'],m['nCCDS'])
            long=max(short,m['nCCDL'])
            rw=max(short,m['nCL']+m['nBL']+2-m['nCWL'])
            wr=m['nCWL']+m['nBL']
            self.rank_read=max(self.rank_read,t+(max(short,wr+m['nWTRS']) if write else short))
            self.bg_read[g]=max(self.bg_read[g],t+(max(long,wr+m['nWTRL']) if write else long))
            self.rank_write=max(self.rank_write,t+(short if write else rw))
            self.bg_write[g]=max(self.bg_write[g],t+long)
            self.inflight=deque(sorted(self.inflight))
        self.paths[k]=out
        self.link=max(self.paths)
        self.loads[b]+=self.burst
        return out

    def emit(self,op,tick,bank,off,**kw):
        if op in ('RD','WR'):
            limit=max(self.deadline,self.barrier)
            self.stats['timing_ticks']+=max(0,max(limit,self.before)-limit)
            self.stats['link_ticks']+=max(0,tick-max(self.before,limit))
            self.barrier=tick+1
            kw['port']=bank//self.stride
        elif op=='request':
            self.deadline=tick
        elif op in ('ACT','PRE','REFab'):
            self.barrier=tick+1
        super().emit(op,tick,bank,off,**kw)

    @property
    def before(self):
        return max(self.write if self._wr else self.read,
                   self.cas[self._bank]+self.m['nRCDWR' if self._wr else 'nRCDRD'])


def members(n,g):
    if not 1<=g<=min(n,4) or n>4*g:
        raise ValueError('impossible bank-group geometry')
    return [4*(i%g)+i//g for i in range(n)]


def check_trace(d,exe,tmp):
    ports=Counter()
    last=-1
    for x in d.trace:
        if x['op']=='request':
            continue
        assert x['tick']>last
        last=x['tick']
        if x['op'] in ('RD','WR'):
            p=x['port']
            assert x['start_ps']>=ports[p]
            ports[p]=x['end_ps']
    assert d.peak<=d.limit
    return replay(exe,tmp,d.trace)


def micro(s,dest,exe,tmp):
    v=s['matrix']
    rows=[]
    single={}
    for topo,bw,n,g in product(v['topologies'],v['links'],v['banks'],v['bgs']):
        if n>4*g or n<g:
            continue
        ids=members(n,g)
        hw=dict(s['hardware'],supply=topo,link=bw)
        d=Supply(s,hw,[])
        d.label='sequential'
        # Issue independent stripes, maintaining one shared finite request window.
        reqs=[(ids[i%n],i//n*d.burst,False,None) for i in range(v['micro_words'])]
        d.submit(reqs,0,'fifo')
        count=check_trace(d,exe,tmp)
        t=ceil(d.link,d.pu)
        total=d.stats['read_bytes']
        assert total==len(reqs)*d.burst
        if n==1:
            single[topo,bw]=t
        if n==16 and bw==16:
            write_csv(dest/'traces'/('supply_'+topo+'.csv'),d.trace)
        rows.append(dict(id=f'{topo}-{bw}-{n}-{g}',supply=topo,link=bw,banks=n,bgs=g,
            cycles=t,aggregate=total/t,per_bank=total/t/n,efficiency=single[topo,bw]/t/n,
            command_util=count*d.ck/d.link,commands=count,ports=len(d.paths),
            timing_stall=d.stats['timing_ticks']*d.ck/d.pu,return_stall=d.stats['link_ticks']*d.ck/d.pu,
            **d.summary()))
    write_csv(dest/'raw/supply_topology_validation.csv',rows)
    write_csv(dest/'cost_tables/supply.csv',rows)
    return rows
