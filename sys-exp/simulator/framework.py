"""Event contracts. Mock schedules cannot grant admission to a hardware study."""
from dataclasses import dataclass
from math import ceil, isfinite
from collections import Counter

class Blocked(ValueError):pass

class AddressSpace:
    def __init__(self,capacity,alignment):
        if type(capacity)!=int or type(alignment)!=int or min(capacity,alignment)<=0:
            raise Blocked('CAPACITY_UNCONFIRMED')
        self.limit,self.align=capacity,alignment
        self.regions={}
        self.used={}

    def reserve(self,key,offset,size):
        if key in self.regions or offset<0 or offset%self.align or size<=0:
            raise ValueError('BAD_ADDRESS')
        end=offset+ceil(size/self.align)*self.align
        if end>self.limit:raise ValueError('CAPACITY_EXCEEDED')
        if any(offset<b and a<end for a,b in self.regions.values()):raise ValueError('ADDRESS_OVERLAP')
        self.regions[key]=(offset,end)
        self.used[key]=0

    def append(self,key,size):
        if key not in self.regions or size<=0:raise ValueError('BAD_APPEND')
        a,b=self.regions[key]
        if a+self.used[key]+size>b:raise ValueError('KV_OVERFLOW')
        self.used[key]+=size

    def free(self,key):
        if key not in self.regions:raise ValueError('NOT_ALLOCATED')
        del self.regions[key],self.used[key]

@dataclass(frozen=True)
class Command:
    opcode:str
    device:str
    resources:tuple
    duration_ns:float
    op:str
    logical_B:int=0
    physical_B:int=0
    scope:str='MOCK'

OPS='MEM_READ MEM_WRITE KV_ALLOC KV_APPEND KV_FREE ATT_EXEC EXP_EXEC GPU_EXEC DATA_TRANSFER WAIT'.split()

class EventEngine:
    def __init__(self,resources,scope):
        if not resources or len(set(resources))!=len(resources):raise ValueError('RESOURCE_SET')
        self.free=dict.fromkeys(resources,0)
        self.events=[]
        self.done={}
        self.scope=scope

    def issue(self,key,cmd,parents,requests,layer,step,notify=None):
        if cmd.scope!=self.scope or cmd.opcode not in OPS:raise ValueError('COMMAND_SCOPE')
        if not isfinite(cmd.duration_ns) or cmd.duration_ns<=0:raise ValueError('INVALID_TIME')
        if cmd.physical_B<cmd.logical_B or cmd.logical_B<0:raise ValueError('INVALID_BYTES')
        if key in self.done or key in parents or any(x not in self.done for x in parents):
            raise ValueError('DEPENDENCY')
        if not cmd.resources or len(set(cmd.resources))!=len(cmd.resources) or not set(cmd.resources)<=self.free.keys():
            raise ValueError('RESOURCE')
        ready=max((self.done[p] for p in parents),default=0)
        start=max(ready,max(self.free[r] for r in cmd.resources))
        finish=start+cmd.duration_ns
        if not isfinite(finish) or finish<=start:raise ValueError('INVALID_TIME')
        event=dict(event_id=key,parent_event_ids=list(parents),request_ids=list(requests),layer_id=layer,
            token_step=step,operator_type=cmd.op,target_device=cmd.device,resource_ids=list(cmd.resources),
            ready_time_ns=ready,start_time_ns=start,finish_time_ns=finish,queue_time_ns=start-ready,
            transferred_bytes=cmd.physical_B,logical_bytes=cmd.logical_B,status='COMPLETE',scope=cmd.scope,opcode=cmd.opcode)
        self.events.append(event)
        self.done[key]=finish
        for r in cmd.resources:self.free[r]=finish
        if notify:notify(event.copy())
        return event

    def validate(self,count,serial=False):
        if len(self.events)!=count or len(self.done)!=count:raise ValueError('EVENT_LOSS')
        last={}
        free=dict.fromkeys(self.free,0)
        for e in self.events:
            parents=e['parent_event_ids']
            if e['event_id'] in last or any(x not in last for x in parents):raise ValueError('DEPENDENCY')
            if serial and parents!=([next(reversed(last))] if last else []):raise ValueError('BARRIER')
            ready=max((last[x] for x in parents),default=0)
            start,end=e['start_time_ns'],e['finish_time_ns']
            if ready!=e['ready_time_ns'] or not ready<=start<end or start-ready!=e['queue_time_ns']:
                raise ValueError('CAUSALITY')
            for r in e['resource_ids']:
                if r not in free or start<free[r]:raise ValueError('RESOURCE_OVERLAP')
                free[r]=end
            last[e['event_id']]=end
        if last!=self.done or free!=self.free:raise ValueError('LEDGER')
        return True

class GPUAdapter:
    def __init__(self,profiles,scope):
        self.profiles=profiles
        self.scope=scope

    def execute(self,op,shape):
        t=self.profiles.get((op,shape))
        if t is None or not isfinite(t) or t<=0:raise Blocked('GPU_PROFILE')
        return Command('GPU_EXEC','GPU',('GPU',),t,op,scope=self.scope)

class MemoryAdapter:
    def __init__(self,paths,scope):
        self.paths=paths
        self.scope=scope

    def transfer(self,path,fragments,op,opcode='DATA_TRANSFER'):
        p=self.paths.get(path)
        if not p or not p.get('enabled'):raise Blocked('PATH_UNVERIFIED')
        if any(not isinstance(p.get(k),(int,float)) or not isfinite(p[k]) or p[k]<=0
               for k in ['alignment','setup_ns','B_per_ns','sync_ns']) or not p.get('resources'):
            raise Blocked('LINK_UNCALIBRATED')
        if not fragments or any(size<=0 or copies<1 or type(copies)!=int for size,copies in fragments):
            raise ValueError('INVALID_FRAGMENT')
        a=p['alignment']
        physical=sum(ceil(size/a)*a*copies for size,copies in fragments)
        cost=p['setup_ns']+physical/p['B_per_ns']+p['sync_ns']
        return Command(opcode,path,tuple(p['resources']),cost,op,sum(x for x,_ in fragments),physical,self.scope)

def dispatch(routes,placement):
    output={'GPU':[],'EXP':[]}
    for token,row in enumerate(routes):
        if not row or len({e for e,_ in row})!=len(row):raise ValueError('DUPLICATE_EXPERT')
        for expert,weight in row:
            if expert not in placement:raise ValueError('EXPERT_ID')
            if weight<0 or not isfinite(weight):raise ValueError('ROUTER_WEIGHT')
            output[placement[expert]].append((token,expert,weight))
    return output

def combine(routes,results):
    expected={(t,e) for t,row in enumerate(routes) for e,_ in row}
    if set(results)!=expected:raise ValueError('MISSING_OR_EXTRA_RESULT')
    return [sum(w*results[t,e] for e,w in row) for t,row in enumerate(routes)]

class BlockingScheduler:
    def __init__(self,engine):
        self.engine=engine
        self.tail=[]
        self.notifications=[]

    def issue(self,cmd,requests,layer,step):
        key=len(self.notifications)
        e=self.engine.issue(key,cmd,self.tail,requests,layer,step,
                            lambda row:self.notifications.append(row['event_id']))
        self.tail=[key]
        return e

    def validate(self):
        assert self.notifications==list(range(len(self.engine.events)))
        return self.engine.validate(len(self.notifications),serial=True)

def local_event(result):
    """Use an already simulated local interval exactly once, on a private test clock."""
    if result['status']!='LOCAL_ONLY' or result['time_unit']!='ns':
        raise Blocked('RESULT_SCOPE')
    device={'ATT_EXEC':'ATT','EXP_EXEC':'EXP'}[result['task_id']]
    return Command(result['task_id'],device,(device,),result['finish_time']-result['start_time'],
                   'isolated backend interval',scope='LOCAL_ONLY')
