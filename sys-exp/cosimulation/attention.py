"""Dedicated internal column timing probe. No GPU bus charges.
Window barrier is conservative and NOT a physical internal command mapping."""
from contracts import *
from att_dram.integrated.final import InitializeAttDRAM,AttDRAMWorkload
from att_dram.integrated.model import config,Memory,Run
from io_utils import A
from att_dram.integrated.validation import Numeric

class Probe(Memory):
    def __init__(self,h,mode):
        super().__init__(config(),h)
        assert self.scope=='S0'
        self.b=Backend(ATT,{'congestion':2,'backpressure':1}.get(mode,self.limit))
        self.mode=mode;self.log=[]
        assert self.b.n.ck==self.ck
    def submit(self,requests,earliest,policy=None):
        result={};n=self.b.n
        for start in range(0,len(requests),self.limit):
            block=requests[start:start+self.limit]
            # Retire prior reservations before refilling this bounded window.
            self.b.advance_time(max(earliest,self.link,n.time*self.ck))
            qs=[];ix=len(n.commands)
            for bank,off,w,mask in block:
                assert 0<=bank<16 and 0<=off<self.m['bank_size']
                i=len(self.log)+len(qs)
                self.b.parents[self.parent]=self.origin
                q=request(i,self.parent,'ATT_KV_WRITE' if w else 'ATT_KV_READ',(bank<<24)+off,earliest)
                qs.append(q)
            self.peak=max(self.peak,len(qs))
            ret=self.b.batch(qs)
            self.cmd=n.time+1
            self.stats.update(e['command'] for e in n.commands[ix:] if e['command'] not in ('RD','WR'))
            for q,(bank,off,w,mask) in sorted(zip(qs,block),key=lambda x:ret[x[0].request_id]):
                i=q.request_id
                extra={'reference':0,'congestion':0,'backpressure':0,'fixed':9,'intermittent':12*(i%5==0)}[self.mode]*self.pu
                begin=max(self.link,ret[i]+extra)
                self.link=begin+self.service;self.paths[0]=self.link
                if w:self.last_write=self.link
                self.stats['WR' if w else 'RD']+=1
                self.stats['write_bytes' if w else 'read_bytes']+=self.burst
                self.stats['link_ps']+=self.service
                self.loads[bank]+=self.burst
                self.log.append(dict(**asdict(q),phase=self.label,accept_ps=n.rows[i]['accept']*n.ck,
                    completion_ps=ret[i],source=n.rows[i]['source'],s0_start_ps=begin,ready_ps=self.link,valid_B=mask or self.burst))
                result[bank,off,w]=self.link
        return result

def run(k,mode='reference',append=False,detail=False,probe=None,origin=0,parent=None):
    name=parent or f'k{k}_{mode}'+('_append' if append else '')
    dev=InitializeAttDRAM(AttDRAMWorkload(32,k,128),A,fast=False)
    p=dev.AllocateKVCache()
    d=probe or Probe(dev.h,mode)
    origin=ceil(origin,d.pu)*d.pu
    d.parent=name;d.origin=origin
    dev.d=dev.buf.d=d;dev.now=origin//d.pu
    count=len(d.log);cmd=len(d.b.n.commands)
    if append:dev.AppendKV()
    test=Numeric(dev.w) if detail and not append else None
    sim=Run(dev.w,dev.plan,dev.h,trace=detail,dram=d,start=dev.now,fast=False,
            vtb=dev.buf if append else None,values=test(dev.w,dev.plan) if test else None)
    z=sim.run()
    if test:
        test(dev.w,dev.plan,sim)
        assert test.rows[0]['passed']
    raw=d.log[count:]; commands=d.b.n.commands[cmd:]
    assert len(raw)==sum(c['command'] in ('RD','WR') for c in commands)
    assert all(r['arrival_time']<=r['accept_ps']<r['completion_ps']<=r['s0_start_ps']<r['ready_ps']<=sim.now*d.pu for r in raw)
    assert z['RD']==sum(x['request_type']=='ATT_KV_READ' for x in raw)
    assert z['macs']==dev.w.macs and d.peak<=d.limit
    assert all(any(b==r['address']>>24 and 0<=(r['address']%(1<<24))-x<16384 for _,_,_,b,x in dev.plan.extents) for r in raw)
    if not probe:
        d.b.n.close()
        dump(f'logs/{name}.json',dict(extents=dev.plan.extents,numeric=test.rows if test else [],stats=z,
             unavailable=['timing_stall','return_stall','hit','hit_rate'],phases=Counter(x['phase'] for x in raw)))
        if detail:
            lines(name+'_memory.jsonl',raw);lines(name+'_commands.jsonl',commands);lines(name+'_pu.jsonl',sim.rows)
    return dict(case=name,scope='isolated native CAS proxy + S0',kind=dev.w.kind,strategy=dev.strategy,mode=dev.plan.mode,
        length=dev.w.length,query_ready_ps=origin,visible_ps=dev.now*d.pu,finish_ps=sim.now*d.pu,pu_ps=d.pu,
        cycles=sim.now-origin//d.pu,requested=len(raw),completed=len(raw),pending=0,rejected=len(d.b.n.rejected),front_retries=d.b.refused,front_limit=d.b.limit,
        internal_read_B=z['read_bytes'],internal_write_B=sum(x['size_bytes'] for x in raw if x['request_type']=='ATT_KV_WRITE'),
        logical_B=sum(x['valid_B'] for x in raw),physical_B=32*len(raw),external_B=0,peak_window=d.peak,limit=d.limit,
        ACT=sum(c['command']=='ACT' for c in commands),PRE=sum(c['command']=='PRE' for c in commands),
        stalls_unit='aggregate local counters',**{v:z[v] for v in 'issue_cycles memory_wait fifo_wait fifo_peak pcontext_wait softmax_beats vtb_bypass macs'.split()},status='PASS')
if __name__=='__main__':
    import torch,yaml
    torch.manual_seed(yaml.safe_load((A/'config_snapshot.yaml').read_text())['seed'])
    torch.set_num_threads(1)
    out=[run(k,detail=k==4) for k in (32,4,1)]
    out.extend(run(4,m) for m in ['fixed','intermittent','congestion','backpressure'])
    out.append(run(4,append=True,detail=True))
    assert out[-1]['internal_write_B'] and all(q['cycles']>out[1]['cycles'] for q in out[3:-1])
    table('attention_supply_tests.csv',out)
