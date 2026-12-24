"""Arrival callbacks and persistent residency layered on the Phase A event loop."""
from collections import Counter, deque
import ctypes as C
import numpy as np
from expert_sim.computing_group import Channel, EventQueue, Fabric, Task, World
from math import ceil

class Queue(EventQueue):
    high=0
    def push(self,*args):
        super().push(*args)
        self.high=max(self.high,len(self._heap))


class MeteredChannel(Channel):
    def __init__(self,p,ids,expected,span,path):
        if expected>=2**31:raise OverflowError('fragment id')
        super().__init__(p,ids,expected,library='libdie.so')
        # Large complete logs are retained only for bounded representative traces.
        self.capture=bool(path)
        self.lib.observe_stream(self.ptr,span,bytes(path) if path else b'')

    def stats(self):
        k=super().stats()
        count=self.lib.read_windows(self.ptr,None)
        self.windows=a=np.empty((count,17,9),np.int64)
        self.lib.read_windows(self.ptr,C.c_void_p(a.ctypes.data))
        totals=a.sum((0,1)).tolist()
        assert totals[0]==k['mac_busy_cycles']==totals[3]+totals[4]
        assert totals[1]==(k['local_transfer_cycles'] if self.p['rate'] else 0)
        assert totals[8]==(0 if self.p['rate'] else k['issued'])
        assert totals[5]==k['weight_supply_stall_cycles'] and totals[6]==k['arbitration_wait']
        assert totals[7]==k['act_count']+k['pre_count']+k['refresh_count']+(0 if self.p['rate'] else k['issued'])
        return k


class Invocation(Task):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.detail=bool(self.w.path and self.tid<2)

    def start(self,b,dot):
        op,t,e,row,col,length=dot
        idx=self.w.idx[self.members[b]]
        assert idx not in self.w.live
        job=self.w.jobs[self.tid]
        address=self.place.addr(b,op,row,col,length)
        ch=self.w.channel
        ch.lib.stream_start_tagged(ch.ptr,idx,["Gate","Up","Down"].index(op),t,e,row,col,
            length,address,self.tid,job["token_id"],job["expert_id"],self.gid)
        self.w.live[idx]=(self,b,dot,self.now)

    def complete(self):
        r=super().complete()
        job=self.w.jobs[self.tid]
        r.update(job,queue_wait=self.started-job['task_arrival_time'],response=self.end-job['task_arrival_time'])
        assert r['response']==r['queue_wait']+r['service']
        assert r['base_addresses']==self.w.lookup(job)['gate_weight_addresses']
        r['backpressure']=sum(c['start_cycle']-c['ready_cycle'] for c in self.comms)
        for key in ('dependency','activation','output'):
            r[key]=sum(b.wait[key] for b in self.banks)
        self.w.observe(self)
        return r


class Die(World):
    def __init__(self,p,cfg,table,jobs,span=32768,path=None):
        self.p=p
        self.cfg=cfg
        self.table=table
        self.groups=table.groups
        self.members=sum(self.groups,[])
        self.idx={b:i for i,b in enumerate(self.members)}
        self.q=Queue()
        self.span=span
        self.path=path
        self.current={}
        self.live={}
        self.records=[]
        self.fabric=Fabric(p)
        self.fabric.local_reducer=True
        self.waiting=[deque() for g in self.groups]
        self.jobs=[]
        self.faustats=Counter()
        self.aux=Counter()
        self.samples=[]
        self.ready_jobs=[[] for g in self.groups]
        self.dispatch_trace=[]
        self.finished=set()
        if len(jobs)!=p['tasks'] or not jobs:raise ValueError('task count')
        ordered=sorted(jobs,key=lambda x:(x['task_arrival_time'],x['task_id']))
        assert len({x['task_id'] for x in jobs})==len(jobs)
        assert all(i==x['task_id'] and (x['layer_id'],x['expert_id']) in table.rows for i,x in enumerate(jobs))
        for job in jobs:
            j=self.lookup(job)['ecg_id']
            self.jobs.append(dict(job,target_ecg_id=j))
        for job in ordered:
            i=job['task_id'];j=self.jobs[i]['target_ecg_id']
            self.q.push(job['task_arrival_time'],lambda i=i,j=j:self.arrive(i,j),'arrival')
        n=len(self.groups[0])
        h,d=p['hidden'],p['intermediate']
        rows,cols=(h//n,d) if p['layout']=='B' else (h,d//n)
        self.expected=(2*d*ceil(2*h/p['gran'])+n*rows*ceil(2*cols/p['gran']))*len(jobs)
        self.channel=MeteredChannel(p,self.members,self.expected,span,path)

    def lookup(self,t):
        return self.table.rows[t['layer_id'],t['expert_id']]

    def arrive(self,i,j):
        self.waiting[j].append(i)
        self.ready_jobs[j].append((self.q.now,1))
        if j not in self.current:self.launch(j)

    def launch(self,j):
        i=self.waiting[j].popleft()
        assert j not in self.current
        self.ready_jobs[j].append((self.q.now,-1))
        self.dispatch_trace.append(dict(task_id=i,ecg_id=j,dispatch_time=self.q.now,
                                        arrival_time=self.jobs[i]['task_arrival_time']))
        task=Invocation(self,i,j,self.lookup(self.jobs[i])['slot'])
        assert task.started==self.q.now
        self.current[j]=task

    def drive(self):
        stats=super().drive()
        self.finished={r['task_id'] for r in self.records}
        stats['event_heap_peak']=self.q.high
        return stats

    def observe(self,s):
        for e in s.events:
            op=e['resource']
            b=s.members[e['bank_id']]
            start,end=e['start_cycle'],e['end_cycle']
            if op!='MAC':
                self.faustats[op]+=end-start
                while start<end:
                    win=start//self.span
                    right=min(end,(win+1)*self.span)
                    self.aux[win,b,op]+=right-start
                    start=right
            if self.path and s.tid<2:
                self.samples.append((s.tid,b,e))
        for (b,part,port,t) in s.zports.calendar:
            self.aux[t//self.span,s.members[b],'Z_port']+=1
        if self.path and s.tid<2:
            for e in s.zports.trace:
                self.samples.append((s.tid,s.members[e['bank_id']],dict(e,resource='Z_port')))
