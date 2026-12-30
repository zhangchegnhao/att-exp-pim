from core import *
from attention import InitializeAttDRAM,AttDRAMWorkload,A,Memory,Run,Numeric
class Local(Memory):
    def __init__(self,d,h,base):
        super().__init__(config(),h);self.domain=d;self.base=base;self.history=[]
        assert self.scope=='S0'
    def submit(self,requests,earliest,policy=None):
        ans={};d=self.domain
        for i in range(0,len(requests),self.limit):
            block=requests[i:i+self.limit]
            assert all(0<=b<16 and 0<=o<self.m['bank_size'] for b,o,w,m in block)
            qs=[(1,self.base+(b<<24)+o,w,mask or self.burst) for b,o,w,mask in block]
            records=d.batch(qs,earliest)
            self.peak=max(self.peak,len(block));self.cmd=d.now//d.ck+1
            for (b,o,w,mask),r in zip(block,records,strict=True):
                # One local column transfer via S0, never add a second S0 delay.
                assert r['generated_ps']>=self.origin and r['bank']%16==b
                r.update(phase=self.label,ready_ps=r['poll_ps'],step=self.step,local_bank=b)
                self.history.append(r)
                self.link=max(self.link,r['ready_ps']);self.paths[0]=self.link
                if w:self.last_write=max(self.last_write,r['ready_ps'])
                self.stats['WR' if w else 'RD']+=1
                self.stats['write_bytes' if w else 'read_bytes']+=32
                self.stats['link_ps']+=r['end_ps']-r['start_ps']
                self.loads[b]+=32;ans[b,o,w]=r['ready_ps']
        return ans

class Context:
    def __init__(self,d,k=4,channel=0):
        self.domain=d;self.dev=a=InitializeAttDRAM(AttDRAMWorkload(32,k,128),A,fast=False)
        a.AllocateKVCache()
        assert a.strategy=='Extended-M6'
        base=d.base[1]+(channel<<30)
        assert owner(base>>28)==1
        self.mem=a.d=a.buf.d=Local(d,a.h,base)
    def task(self,append=False,detail=False):
        a=self.dev;d=self.domain;m=self.mem
        start=ceil(d.now,m.pu)*m.pu;d.advance(start)
        a.now=start//m.pu;m.origin=start;m.step=a.w.step+int(append)
        old=len(m.history);before=d.stats()
        if append:a.AppendKV()
        t=a.now
        check=Numeric(a.w) if detail and not append else None
        sim=Run(a.w,a.plan,a.h,trace=detail,dram=m,start=t,fast=False,
            vtb=a.buf if append else None,values=check(a.w,a.plan) if check else None)
        z=sim.run()
        if check:
            check(a.w,a.plan,sim);assert check.rows[0]['passed']
        assert sim.now*m.pu>=d.now
        d.advance(sim.now*m.pu)
        a.now=sim.now;a.phase='complete'
        raw=m.history[old:];after=d.drain()
        assert len(raw)==after['completed']-before['completed'] and after['external_B']==before['external_B']
        assert all(r['ready_ps']<=d.now for r in raw)
        pages={(b,x//16384) for _,_,_,b,x in a.plan.extents}
        assert all((r['local_bank'],(r['address']%(1<<24))//16384) in pages for r in raw)
        assert z['macs']==a.w.macs and m.peak<=m.limit
        if detail:
            lines('logs/'+d.name+'_pu.jsonl',sim.rows)
            dump('logs/'+d.name+'_map.json',dict(extents=a.plan.extents,numeric=check.rows if check else []))
        return dict(case=d.name,mode=a.plan.mode,strategy=a.strategy,kind=a.w.kind,L=a.w.length,start_ps=start,
            visible_ps=t*m.pu,finish_ps=d.now,cycles=sim.now-start//m.pu,read_B=z['read_bytes'],
            peak_window=m.peak,window_bound=m.limit,**{k:z[k] for k in 'macs issue_cycles memory_wait softmax_beats fifo_wait fifo_peak pcontext_wait vtb_bypass'.split()},
            **{'dram_'+k:after[k]-before[k] for k in metrics if k!='peak_per_channel'},pending=after['pending']),raw
    def release(self,drain):
        a=self.dev;d=self.domain
        a.now=ceil(d.now,self.mem.pu)
        a.ReleaseContext(drain=drain)
        d.advance(a.now*self.mem.pu)
def validate_attention(raw):
    ev=[json.loads(x) for x in open(D/'logs/D02_pu.jsonl')]
    from collections import defaultdict
    stages=defaultdict(list);words=defaultdict(list);arrivals=defaultdict(list)
    for x in ev:
        b=x.get('src');k=x.get('block')
        if b is None or k is None:continue
        stages[b,k].append(x)
        if x['event']=='WORD_READY':words[b,x['stage']].append(x['cycle']*M['pu_ps'])
    for r in raw:arrivals[r['local_bank'],r['phase']].append(r['ready_ps'])
    assert words.keys()==arrivals.keys()
    for key,a in arrivals.items():assert all(t>=r for t,r in zip(sorted(words[key]),sorted(a),strict=True))
    chains=0;issues=0
    for g,events in stages.items():
        for phase in ['qk','pv']:
            w=sorted(x['cycle'] for x in events if x['event']=='WORD_READY' and x['stage']==phase)
            mac=sorted(x['cycle'] for x in events if x['event']==phase.upper()+'_ISSUE')
            assert len(mac)==len(w)*8 and all(t>=w[i//8] for i,t in enumerate(mac))
            issues+=len(mac)
        for h in {x['head'] for x in events if x['event']=='SOFTMAX_START'}:
            ts=[min(x['cycle'] for x in events if x['head']==h and x['event']==k) for k in ('SCORE_READY','SOFTMAX_START','SOFTMAX_COMPLETE','WEIGHT_READY','PV_ISSUE')]
            assert ts==sorted(ts);chains+=1
    assert chains==128 and issues==65536
    first={s:min(x['cycle'] for x in stages[0,0] if x['event']==s) for s in ('QK_START','QK_ISSUE','SOFTMAX_START','SOFTMAX_COMPLETE','WEIGHT_READY','PV_ISSUE')}
    first.update({s:next(r for r in raw if r['phase']==s and r['local_bank']==0) for s in ['qk','pv']})
    dump('att_dependency_validation.json',dict(status='PASS',case='D02',first=first,chains=chains,words=len(raw),issues=issues,scope='bank/stage prefix + per-head dependency, numerical fixture'))
if __name__=='__main__':
    import torch
    torch.manual_seed(yaml.safe_load((A/'config_snapshot.yaml').read_text())['seed']);torch.set_num_threads(1)
    tests=[]
    with open(D/'att_unified_request_trace.jsonl','w') as fp:
        for label,k in [('D01',32),('D02',4),('D03',1),('D04',4)]:
            ctx=Context(Domain(label,slow_att=label=='D04'),k)
            z,raw=ctx.task(detail=label=='D02')
            for r in raw:fp.write(json.dumps(dict(case=label,**r),separators=(',',':'))+'\n')
            print(label,z['cycles'],z['memory_wait'],z['fifo_wait'],flush=True)
            if label=='D02':validate_attention(raw)
            tests.append(z)
    assert tests[3]['cycles']>tests[1]['cycles'] and tests[3]['memory_wait']>tests[1]['memory_wait']
    assert all(x['fifo_wait']>0 for x in tests)
    table('att_unified_supply_results.csv',tests)
