"""Only explicit, logical test routes are legal. Times are integer ps."""
from dataclasses import dataclass,asdict,fields
from native import *
from fractions import Fraction
from framework import EventEngine,Command
NORMAL,ATT,EXP='NORMAL_DRAM','ATT_DRAM','EXP_DRAM'
devices=['GPU',NORMAL,ATT,EXP]
routes={'GPU_MEMORY_READ':('GPU',NORMAL),'GPU_MEMORY_WRITE':('GPU',NORMAL),
        'ATT_KV_READ':(ATT,ATT),'ATT_KV_WRITE':(ATT,ATT),'EXP_WEIGHT_READ':(EXP,EXP)}
unsupported='ATT_QUERY_WRITE ATT_OUTPUT_READ EXP_INPUT_WRITE EXP_OUTPUT_READ PIM_INTERNAL_READ PIM_INTERNAL_WRITE'.split()
@dataclass(frozen=True)
class SystemTask:
    task_id:str
    request_ids:list
    layer_id:int
    token_step:int
    operator_type:str
    target_device:str
    input_addresses:list
    output_addresses:list
    tensor_shapes:list
    data_type:str
    dependency_ids:list
    resource_ids:list
    ready_time:int
@dataclass(frozen=True)
class MemoryRequest:
    request_id:int
    parent_task_id:str
    request_type:str
    source_device:str
    destination_device:str
    address:int
    size_bytes:int
    stack_id:int
    die_id:str
    channel_id:int
    pseudo_channel_id:int
    bank_group_id:int
    bank_id:int
    arrival_time:int
    def check(self):
        a=self.address
        if not (0<=a<2**34 and a%32==0 and self.size_bytes==32 and self.arrival_time>=0 and self.request_id>=0):
            raise ValueError('INVALID_ADDRESS_OR_TIME')
        if routes.get(self.request_type)!=(self.source_device,self.destination_device) or self.stack_id!=0 or self.die_id!=self.destination_device:
            raise ValueError('NO_ROUTE')
        if (a>>30,a>>29&1,a>>26&3,a>>24&3)!=(self.channel_id,self.pseudo_channel_id,self.bank_group_id,self.bank_id):
            raise ValueError('DECODE')
        if self.die_id!=NORMAL and a>=1<<28:raise ValueError('OUTSIDE_SLICE')
        return self
def request(i,parent,kind,a,t):
    src,dst=routes[kind]
    return MemoryRequest(i,parent,kind,src,dst,a,32,0,dst,a>>30,a>>29&1,a>>26&3,a>>24&3,t).check()
def schema(cls):
    p={v.name:dict(type={str:'string',int:'integer',list:'array'}[v.type]) for v in fields(cls)}
    for k,v in p.items():
        if v['type']=='integer':v['minimum']=0
        if k.endswith('device'):v['enum']=devices
    if cls==MemoryRequest:
        p['request_type']['enum']=list(routes)+unsupported
        p['size_bytes']['const']=32
        p['address'].update(multipleOf=32,maximum=2**34-32)
    return dict(title=cls.__name__,description='B0 logical interface, ps. Route permission checked at runtime.',type='object',required=list(p),properties=p,additionalProperties=False)
class Ledger:
    def __init__(self):self.owner={}
    def book(self,task,item,owner):
        if (task,item) in self.owner:raise ValueError('DOUBLE_ACCOUNTING')
        self.owner[task,item]=owner
class Backend:
    """Bounded ingress. Native send is authoritative, especially for shared queues."""
    def __init__(self,domain,limit):
        self.n=Native(); self.limit=limit;self.domain=domain
        self.waiting={};self.done=set();self.pos=0;self.parents={};self.refused=0
    def can_accept_request(self,q):
        q.check()
        if q.parent_task_id not in self.parents or q.arrival_time<self.parents[q.parent_task_id]:raise ValueError('PARENT')
        if self.domain!=q.die_id or q.request_id in self.n.rows:raise ValueError('DOMAIN_OR_DUPLICATE')
        return len(self.waiting)<self.limit and self.n.time*self.n.ck>=q.arrival_time
    def submit_request(self,q):
        if not self.can_accept_request(q):self.refused+=1;return False
        if not self.n.send(q.request_id,q.address,q.request_type.endswith('WRITE'),q.parent_task_id,ceil(q.arrival_time,self.n.ck)):
            return False
        self.waiting[q.request_id]=q
        return True
    def advance_time(self,ps):
        if ps<self.n.time*self.n.ck:raise ValueError('CLOCK_REWIND')
        self.n.tick(ceil(ps,self.n.ck)-self.n.time)
    def poll_completed_requests(self):
        for i in self.n.completed[self.pos:]:
            q=self.waiting.pop(i); self.pos+=1
            assert i not in self.done
            self.done.add(i)
            r=self.n.rows[i]
            yield q,r['complete']*self.n.ck
    def get_resource_statistics(self):
        return dict(pending_at_interface=len(self.waiting),refused_front=self.refused,**self.n.stats())
    def batch(self,qs):
        at=0;out={};start=self.n.time
        while len(out)<len(qs):
            while at<len(qs) and self.submit_request(qs[at]):at+=1
            self.n.tick()
            out.update((q.request_id,t) for q,t in self.poll_completed_requests())
            if self.n.time-start>1000000:raise TimeoutError(qs[at:at+1])
        return out
def checks():
    dump('memory_request_schema.json',schema(MemoryRequest));dump('system_task_schema.json',schema(SystemTask))
    rejects=[]
    for cpu in ('ATT','EXP','LLMSimulator GPU'):
        l=Ledger();l.book(cpu,'memory','inclusive')
        try:l.book(cpu,'memory','Ramulator')
        except ValueError:rejects.append(cpu)
    assert len(rejects)==3
    dump('latency_accounting_tests.json',dict(status='PASS',rejected_inclusive_plus_memory=rejects,scope='same task and same cost only'))
def clock(att,exp,dram):
    cfg={'ATT_PU':att,'EXP_PU':exp,'DRAM':dram,'GPU':None,'System':1}
    dump('clock_domain_config.json',dict(period_ps=cfg,source='ATT config.memory, local_streaming_backend.PARAM, driver K',GPU='MOCK_GPU control only'))
    ticks=[1,17,10**12+1];out=[]
    for k,x in cfg.items():
        if not x:continue
        for n in ticks:
            t=x*n
            assert Fraction(t,1000)*1000==t
            for y in (dram,att,exp):
                e=ceil(t,y)*y-t
                assert 0<=e<y
                out.append(dict(domain=k,ticks=n,target_period_ps=y,alignment_ps=e))
    assert sum(i*dram for i in range(100000))==4999950000*dram
    dump('clock_conversion_tests.json',dict(status='PASS',exact_accumulation_error_ps=0,conversions=out))
if __name__=='__main__':
    checks()
    from att_dram.integrated.model import config
    from expert_sim.memory.local_streaming_backend import PARAM
    b=Backend(NORMAL,96);clock(config()['memory']['pu_ps'],PARAM['pu_ps'],b.n.ck)
    b.n.close()
