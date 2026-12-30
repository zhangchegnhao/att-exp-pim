"""These fixtures only exercise software invariants. Never export mock timing as E2E."""
from io_utils import *
from framework import *
from resources import matrix,fixture
from adapters import Attention, Expert, result
from regression import att_cmd
from dataclasses import fields
from att_dram.mapping.placement import AttentionWorkload
from expert_die_sim.placement import Residency
from expert_sim.computing_group import capacity
from collections import Counter

cfg=config(S/'configs/mock.yaml')
assert cfg['scope']=='MOCK'
scope=cfg['scope']
duration=cfg['local_duration_ns']
mem=MemoryAdapter(dict.fromkeys(cfg['paths'],cfg['link']),scope)
gpu=GPUAdapter({(op,'toy'):duration for op in cfg['operators']},scope)

def mock_flow(layers,batch,prompt,outputs):
    engine=EventEngine(cfg['resources'],scope)
    scheduler=BlockingScheduler(engine)
    kv=AddressSpace(cfg['mock_bank_capacity'],cfg['link']['alignment'])
    stride=(prompt+outputs-1)*cfg['mock_kv_bytes_per_token']
    for l in range(layers):kv.reserve(l,l*stride,stride)
    counts=Counter()
    def send(cmd):
        counts[cmd.op]+=1
        scheduler.issue(cmd,[req],l,step)
    def local(code,dev,name):
        send(Command(code,dev,(dev,),duration,name))
    def wire(path,size,name,code='DATA_TRANSFER'):
        send(mem.transfer(path,[(size,1)],name,code))
    def gpu_op(op):
        if op in ('Embedding','Norm1','QKV','QK-Norm','O','Norm2','Router-TopK','HotFFN','FinalNorm','LMHead'):
            wire('Normal-GPU',cfg['mock_weight_bytes_per_op'],op+' weights','MEM_READ')
        send(gpu.execute(op,'toy'))
    # One mock address space is reused only after a request's final free.
    for req in range(batch):
        if req:
            for l in range(layers):kv.reserve(l,l*stride,stride)
        for step in range(outputs):
            n=prompt if not step else 1
            l=-1
            gpu_op('Embedding')
            for l in range(layers):
                if not step:local('KV_ALLOC','ATT','Allocate')
                for op in ['Norm1','QKV','QK-Norm','RoPE']:gpu_op(op)
                if step:wire('GPU-ATT',cfg['mock_vector_bytes'],'Query')
                size=n*cfg['mock_kv_bytes_per_token']
                wire('GPU-ATT',size,'New KV','MEM_WRITE')
                kv.append(l,size)
                local('KV_APPEND','ATT','Append visible')
                assert kv.used[l]==(prompt+step)*cfg['mock_kv_bytes_per_token']
                if not step:gpu_op('CausalAttention')
                else:
                    local('ATT_EXEC','ATT','QK Softmax PV R0')
                    local('WAIT','controller','Attention complete')
                    wire('ATT-GPU',cfg['mock_vector_bytes'],'Attention output')
                for op in ['O','Add1','Norm2','Router-TopK']:gpu_op(op)
                routes=[[(0,.25),(4,.75)]]*n
                work=dispatch(routes,cfg['placement'])
                gpu_op('HotFFN')
                local('WAIT','controller','Hot complete')
                cold=len(work['EXP'])*cfg['mock_vector_bytes']
                wire('GPU-EXP',cold,'Cold input')
                local('EXP_EXEC','EXP','Mock SwiGLU')
                local('WAIT','controller','Cold complete')
                wire('EXP-GPU',cold,'Cold output')
                values={(t,e):t+e for jobs in work.values() for t,e,w in jobs}
                assert combine(routes,values)==[t+3 for t in range(n)]
                gpu_op('Combine')
                gpu_op('Add2')
            for op in ['FinalNorm','LMHead','Sampling']:gpu_op(op)
        for l in range(layers):
            assert kv.used[l]==stride
            kv.free(l)
            local('KV_FREE','ATT','Free')
    assert not kv.regions and scheduler.validate()
    assert counts['Sampling']==batch*outputs and counts['CausalAttention']==layers*batch
    assert counts['QK Softmax PV R0']==layers*batch*(outputs-1)
    assert counts['Combine']==layers*batch*outputs==counts['Mock SwiGLU']
    return engine.events,dict(counts)

def routing():
    patterns=[[[0,1]],[[4,5]],[[0,4]],[[4]]*4,[[4],[5],[6],[7]],[[4,5],[4,6],[4,7],[4,5]]]
    out=[]
    for i,pattern in enumerate(patterns,1):
        routes=[[(e,(j+1)/sum(range(1,len(row)+1))) for j,e in enumerate(row)] for row in pattern]
        work=dispatch(routes,cfg['placement'])
        result_map={}
        for dev,jobs in work.items():
            for t,e,w in jobs:
                assert dev==('GPU' if e<4 else 'EXP') and (t,e) not in result_map
                result_map[t,e]=100*t+e
        actual=combine(routes,result_map)
        ref=[100*t+sum((j+1)*e for j,e in enumerate(row))/sum(range(1,len(row)+1)) for t,row in enumerate(pattern)]
        assert all(abs(a-b)<1e-12 for a,b in zip(actual,ref)) and len(result_map)==sum(map(len,pattern))
        out.append(dict(id=f'D{i:02}',routes=routes,combined=actual,reference=ref,hot=len(work['GPU']),cold=len(work['EXP']),
                        per_expert=dict(Counter(e for _,e in result_map)),scope=scope))
    return out

def exceptions():
    out=[]
    def reject(test,code,fn):
        try:fn()
        except ValueError as e:
            assert code in str(e),(test,e)
            out.append(dict(id=test,expected=code,observed=str(e)))
        else:raise AssertionError(test)
    kv=AddressSpace(16777216,16384)
    kv.reserve('KV',0,kv.limit)
    kv.append('KV',16384)
    out.append(dict(id='E01',observed='one ATT page',bytes=kv.used['KV']))
    kv.append('KV',kv.limit-16384)
    out.append(dict(id='E02',observed='exact logical Bank limit',bytes=kv.used['KV']))
    reject('E03','KV_OVERFLOW',lambda:kv.append('KV',1))
    p,t=fixture()
    reject('E04','CAPACITY_INFEASIBLE',lambda:Residency(p,t.groups,[((0,i),0) for i in range(capacity(p,4)['experts_per_ecg']+1)]))
    reject('E05','CAPACITY_EXCEEDED',lambda:AddressSpace(32,32).reserve('Normal',0,33))
    reject('E06','EXPERT_ID',lambda:dispatch([[(128,1)]],cfg['placement']))
    reject('E07','shape',lambda:AttentionWorkload(32,3,128))
    reject('E08','PATH_UNVERIFIED',lambda:mem.transfer('EXP-weights-GPU',[(32,1)],'read'))
    engine=EventEngine(['GPU'],scope)
    c=gpu.execute('Router-TopK','toy')
    reject('E09','DEPENDENCY',lambda:engine.issue(1,c,[2],[0],0,0))
    reject('E10','RESOURCE',lambda:engine.issue(1,Command('GPU_EXEC','GPU',('GPU','GPU'),1,'bad'),[],[0],0,0))
    reject('X01','ADDRESS_OVERLAP',lambda:kv.reserve('other',0,1))
    reject('X02','GPU_PROFILE',lambda:GPUAdapter({},'LOCAL').execute('QKV','full'))
    reject('X03','CAPACITY_UNCONFIRMED',lambda:AddressSpace(None,32))
    reject('X04','PATH_UNVERIFIED',lambda:MemoryAdapter({},'LOCAL').transfer('GPU-ATT',[(32,1)],'Q'))
    reject('X05','DEPENDENCY',lambda:engine.issue(1,c,[1],[0],0,0))
    reject('X06','INVALID_TIME',lambda:engine.issue(1,Command('WAIT','GPU',('GPU',),-1,'bad'),[],[0],0,0))
    reject('X07','COMMAND_SCOPE',lambda:EventEngine(['GPU'],'LOCAL').issue(1,c,[],[0],0,0))
    engine.issue(1,c,[],[0],0,0)
    e=engine.issue(2,c,[],[0],0,0)
    assert e['queue_time_ns']==duration and engine.validate(2)
    reject('X08','EVENT_LOSS',lambda:engine.validate(3))
    e['start_time_ns']=0
    e['queue_time_ns']=0
    reject('X09','RESOURCE_OVERLAP',lambda:engine.validate(2))
    cmd=mem.transfer('GPU-ATT',[(33,2),(1,1)],'Q')
    assert cmd.logical_B==34 and cmd.physical_B==160 and cmd.duration_ns==162
    return out

if __name__=='__main__':
    write('adapter_interface_schema.json',dict(opcodes=OPS,attention=[f.name for f in fields(Attention)],expert=[f.name for f in fields(Expert)],
         result=list(result('id',None,None,None,None,None)),event=list(mock_flow(1,1,1,1)[0][0]),time='ns',unavailable=None))
    write('event_engine_validation.json',dict(tests=exceptions(),status='PASS',scope='unit only'))
    write('routing_tests.json',routing())
    validations=[]
    for name,c in matrix():
        if name.startswith('F'):continue
        events,counts=mock_flow(*c)
        validations.append(dict(id=name,shape=c,event_count=len(events),counts=counts,scope='MOCK, toy tensors and timings'))
        if name=='B01':
            lines('raw/MOCK_B01.jsonl',events)
    write('execution_flow_validation.json',validations)
    print('Mock control flow only',[(x['id'],x['event_count']) for x in validations])
    local=[]
    for case in ['G1_128','G4_128','G8_128','G32_128','A04','A05','A06']:
        r=read(O/'raw'/f'{case}.json')
        cmd=local_event(r['result'])
        sim=EventEngine(cmd.resources,'LOCAL_ONLY')
        req=[r['command']['request_id']] if 'command' in r else sorted({j['token_id'] for j in r['jobs']})
        local.append(sim.issue(case,cmd,[],req,0,0))
        assert sim.validate(1)
    lines('local_execution_trace.jsonl',local)
    small=config(S/'configs/mock_128KiB.yaml')
    assert small['scope']=='MOCK'
    for name,c in matrix():
        if name not in ('B05','B06'):continue
        store=AddressSpace(small['mock_bank_capacity'],small['link']['alignment'])
        stride=(c[2]+c[3]-1)*small['mock_kv_bytes_per_token']
        try:
            for i in range(c[0]):store.reserve(i,i*stride,stride)
        except ValueError as exc:
            assert str(exc)=='CAPACITY_EXCEEDED'
            print(name,'MOCK 128 KiB rejected',i,str(exc))
        else:raise AssertionError('expected mock capacity rejection')
