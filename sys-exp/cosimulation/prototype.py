"""Strictly blocking integration. Driver for normal, dedicated timing proxy for ATT,
persistent native ECG Die for EXP. No physical shared controller claim."""
from contracts import *
from attention import Probe,run,InitializeAttDRAM,AttDRAMWorkload,A
from experts import fixture,local,tasks
from framework import GPUAdapter,MemoryAdapter
from experiments.run_phase_b import Die,make_config,CONFIG,check_links
from expert_die_sim.task_manager import Queue
import yaml, time,resource
mock=yaml.safe_load((X.parent/'configs/mock.yaml').read_text())
assert mock['scope']=='MOCK'
class Records(list):
    def append(self,row):
        super().append(row)
        self.on_finish(row)

class Chain:
    def __init__(self,name):
        self.name=name
        self.engine=EventEngine(mock['resources'],'MOCK')
        self.ledger=Ledger();self.events=[];self.now=0
        self.gpu=GPUAdapter({(op,'fixture'):mock['local_duration_ns'] for op in mock['operators']},'MOCK')
        self.link=MemoryAdapter({key:mock['link'] for key in mock['paths']},'MOCK')
        self.normal=Backend(NORMAL,16)
        self.att=Probe(InitializeAttDRAM(AttDRAMWorkload(32,4,128),A).h,'reference')
        self.local=[];self.count=0
    def key(self):return f'{self.name}.{len(self.events)}'
    def add(self,cmd,owner,meta=None):
        from dataclasses import replace
        if isinstance(cmd.duration_ns,float):cmd=replace(cmd,duration_ns=Fraction(str(cmd.duration_ns)))
        key=self.key();parents=[self.events[-1]['task_id']] if self.events else []
        for component in (['compute','memory','local_transport'] if cmd.opcode in ('ATT_EXEC','EXP_EXEC') else [cmd.opcode]):
            self.ledger.book(key,component,owner)
        evt=self.engine.issue(key,cmd,parents,[0],self.layer,0)
        assert evt['start_time_ns']*1000==self.now
        before=self.now;self.now=int(evt['finish_time_ns']*1000)
        assert self.now==evt['finish_time_ns']*1000
        task=SystemTask(key,[0],self.layer,0,cmd.op,cmd.device if cmd.device in devices else (ATT if 'ATT' in cmd.device else EXP),
             [parents[0]+'/out'] if parents else ['token'],[key+'/out'],[[cmd.logical_B]] if cmd.logical_B else [],'opaque bytes',parents,list(cmd.resources),before)
        self.events.append(dict(**asdict(task),start_ps=before,finish_ps=self.now,owner=owner,scope='MOCK_GPU + MOCK_LINK + isolated local timing',detail=meta,bytes=cmd.physical_B))
    def op(self,name):self.add(self.gpu.execute(name,'fixture'),'MOCK_GPU')
    def move(self,route,size,op):
        self.add(self.link.transfer(route,[(size,1)],op),'MOCK_LINK',dict(route=route,sync_ns=mock['link']['sync_ns']))
    def pre(self,i):
        self.layer=i
        b=self.normal;n=b.n
        key=self.key();b.parents[key]=self.now
        b.advance_time(self.now)
        q=request(i,key,'GPU_MEMORY_READ',i*32,self.now)
        finish=b.batch([q])[i]
        self.add(Command('MEM_READ',NORMAL,('controller','command','IO'),Fraction(finish-self.now,1000),'GPU input read',32,32),'Native callback',
             dict(**asdict(q),accept_ps=n.rows[i]['accept']*n.ck,completion_ps=finish))
        if self.name!='G02':
            self.op('QKV')
            self.move('GPU-ATT',32*128*2+4*128*4,'Query + K/V')
            z=run(4,append=True,probe=self.att,origin=self.now,parent= self.key())
            assert z['query_ready_ps']>=self.now
            self.local.append(z);self.count+=z['requested']
            self.add(Command('ATT_EXEC',ATT,('ATT',),Fraction(z['finish_ps']-self.now,1000),'Append + GQA'),'ATT inclusive',z)
            self.move('ATT-GPU',32*128*4,'Attention result')
            self.op('O')
        if self.name!='G01':
            self.op('Router-TopK')
            self.move('GPU-EXP',self.p['hidden']*2,'Expert input')
            tick=ceil(self.now,local.PARAM['pu_ps'])
            self.die.jobs[i].update(task_arrival_time=tick,token_arrival_time=tick)
            self.die.q.push(tick,lambda:self.die.arrive(i,self.die.jobs[i]['target_ecg_id']),'arrival')
    def finish(self,row):
        tick=local.PARAM['pu_ps']
        assert row['start']*tick>=self.now
        self.add(Command('EXP_EXEC',EXP,('EXP',),Fraction(row['end']*tick-self.now,1000),'Balanced G4'),'EXP inclusive',row)
        self.move('EXP-GPU',row['output_bytes'],'Expert result')
        self.op('Combine')
        if self.layer+1<self.layers:self.pre(self.layer+1)
    def execute(self,layers):
        self.layers=layers
        if self.name!='G01':
            self.p,t=fixture(layers)
            # Keep resources alive. Replace initial speculative arrivals with one
            # released by the dependency callback for each invocation.
            self.die=Die(self.p,make_config(self.p,len(t.groups[0])),t,tasks([[0]]*layers,[0]*layers),CONFIG['window'])
            self.die.q=Queue();self.die.q.push(0,lambda:None)
            self.die.records=Records();self.die.records.on_finish=self.finish
        self.pre(0)
        if self.name!='G01':
            s=self.die.drive();check_links(self.die.fabric.trace)
            self.local.append(s);self.count+=s['accepted']
        assert self.engine.validate(len(self.events),serial=True)
        assert self.layer+1==layers and not self.normal.waiting and not self.att.b.waiting
        for b in (self.normal,self.att.b):
            b.n.close()
            self.local.append(dict(backend=b.domain,commands=len(b.n.commands),ticks=b.n.time,accepted=len(b.n.rows),completed=len(b.done)))
        self.count+=len(self.normal.done)
        return self.events, self.local
if __name__=='__main__':
    out=[];events=[];previous=None
    for case,name,layers in [('G01','G01',1),('G02','G02',1),('G03','G03',1),('G04','G04',2),('G05','G05',2),('G08','G03',1)]:
        t=time.perf_counter()
        c=Chain(name);ev,local_stats=c.execute(layers)
        wall=time.perf_counter()-t
        if case=='G03':previous=ev,local_stats
        if case=='G08':assert previous==(ev,local_stats)
        dump('logs/'+case+'.json',dict(events=ev,local=local_stats))
        events.extend(dict(case=case,**e) for e in ev)
        out.append(dict(case=case,status='PASS',scope='MOCK_GPU MOCK_LINK control only',layers=layers,events=len(ev),
            host_wall_s=wall,host_peak_self_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            host_peak_child_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            events_per_host_s=len(ev)/wall,requests=c.count,requests_per_host_s=c.count/wall,output_B=(D/'logs'/(case+'.json')).stat().st_size,
            dependency_violations=0,resource_violations=0,double_accounting_violations=0))
    lines('cosimulation_event_trace.jsonl',events)
    table('cosimulation_results.csv',out)
