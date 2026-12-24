"""Offline projection of exact online counts and half-open intervals."""
from collections import defaultdict
import csv
import numpy as np

def intervals(rows,span,end):
    out=np.zeros((end+span-1)//span)
    for a,b in rows:
        while a<b:
            j=a//span
            right=min(b,(j+1)*span)
            out[j]+=right-a
            a=right
    return out

def windows(case,raw,span):
    end=case['summary']['makespan']
    bins=raw['bins']
    count=len(bins)
    start=np.arange(count)*span
    durations=np.minimum(span,end-start)
    dc=np.diff(np.maximum(1,(np.r_[start,end]*1000+768)//769))
    def add(name,b,v,denom=durations):
        for j,val in enumerate(v):
            fraction=float(val/denom[j]) if denom[j] else 0.
            if name!='queue_depth':assert 0<=fraction<=1,(name,b,j,fraction)
            yield dict(window=j,start_cycle=int(start[j]),duration=int(durations[j]),resource=name,
                       id=b,count=int(val),denominator=int(denom[j]),value=fraction)
    aux=defaultdict(lambda:np.zeros(count))
    for j,b,op,val in raw['aux']:aux[b,op][j]+=val
    for b in range(16):
        for i,name in enumerate(['MAC','local_supply','FIFO_fill','input_read','Z_down','weight_wait','M2_denied']):
            yield from add(name,b,bins[:,b,i],durations*(8 if i==2 else 1))
        for op,name in enumerate(['SiLU','MUL','Reducer','Z_other']):
            yield from add(name,b,aux[b,op])
        yield from add('Z_port',b,aux[b,3]+bins[:,b,4])
    yield from add('commands',0,bins[:,16,7],dc)
    yield from add('RD',0,bins[:,:,8].sum(1),dc)
    for i in range(5):
        links=raw['links']
        arr=links[links[:,0]==i]
        yield from add('bus',i,intervals(arr[:,3:5],span,end))
        # Union of periods when at least one reservation is waiting.
        merged=[]
        for a,b in sorted(arr[:,2:4].tolist()):
            if a==b:continue
            if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
            else:merged.append([a,b])
        yield from add('bus_wait',i,intervals(merged,span,end))
    for j in range(len(case['queues'])):
        periods=[(t['task_arrival_time'],t['start']) for t in case['tasks'] if t['ecg_id']==j]
        v=intervals(periods,span,end)
        assert sum(v)==case['queues'][j]['queue_cycles']
        yield from add('queue_depth',j,v)

def events(case,path):
    import json
    tasks={r['task_id']:r for r in case['tasks']}
    def event(tid,resource,b,a,g,s,e,op,reason='NONE',block='UNKNOWN',**kw):
        assert a<=g<=s<=e
        t=tasks.get(tid,{})
        return dict(resource_id=f'{resource}/{b}',resource_type=resource,task_id=tid,
            token_id=t.get('token_id','UNKNOWN'),expert_id=t.get('expert_id','UNKNOWN'),
            ecg_id=t.get('ecg_id','UNKNOWN'),request_time=a,grant_time=g,start_time=s,end_time=e,
            operation_type=op,wait_reason=reason,blocking_task_id=block,**kw)
    for tid,t in tasks.items():
        a,g=t['task_arrival_time'],t['start']
        yield event(tid,'ECG',t['ecg_id'],a,g,g,t['end'],'service','FIFO' if g>a else 'NONE')
    for tid,b,x in json.loads((path/'events.json').read_text()):
        s=x['start_cycle']
        a=x.get('request_cycle',x.get('ready_cycle',s))
        yield event(tid,x['resource'],b,a,s,s,x['end_cycle'],x['operation'],
                    'UNKNOWN' if s>a else 'NONE',active_beats=x.get('active_beats',''))
    def read(name):
        with (path/(name+'_trace.csv')).open() as f:yield from csv.DictReader(f)
    prev={}
    for x in read('communication'):
        link=x['link']
        a,s,e=map(int,(x['ready'],x['start'],x['end']))
        p=prev.get(link)
        block=p[0] if p and p[1]<=a<p[2] and p[2]==s else 'UNKNOWN'
        yield event(int(x['task']),'link',link,a,s,s,e,x['operation'],'reservation' if s>a else 'NONE',block)
        prev[link]=(int(x['task']),s,e)
    req={x['request_id']:x for x in read('weight_request')}
    for x in read('weight_completion'):
        r=req.get(x['request_id'])
        if not r:continue
        tid,b=int(r['task_id']),int(r['physical_bank_id'])
        a,g=int(r['earliest_issue_ps'])/1000,int(r['accepted_ps'])/1000
        s,e=int(x['command_issue_ps'])/1000,int(x['completion_ps'])/1000
        yield event(tid,'weight',b,g,s,s,e,r['matrix_type'],'UNKNOWN' if s>g else 'NONE')
        yield event(tid,'FIFO',b,a,g,g,e,'reserve_to_return','credit' if g>a else 'NONE')
    for x in read('mac_beat'):
        t=int(x['pu_cycle'])
        yield event(int(x['task_id']),'Z_read' if x['operation']=='Down' else 'input_read',
                    x['physical_bank_id'],t,t,t,t+1,x['operation'])
    for x in read('dram_command'):
        t=int(x['global_time_ps'])/1000
        yield event(int(x['task_id']),'command',0,t,t,t,t+.769,x['command'],'UNKNOWN')
