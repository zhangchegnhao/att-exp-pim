from base3 import *
from communication_adapter import CommunicationAdapter
from framework import Command,EventEngine
from fractions import Fraction
registry=read(o/'stack_resource_registry.json');bs=registry['banks']
assert ref['timing']['nBL']==2 and ref['timing']['tCK_ps']==769
a={};scope={}
for tag,file,k in [('A','normal_weight_mapping','Normal'),('B','kv_cache_placement','ATT'),('D','expert_weight_fragment_mapping','EXP')]:
    for r in rows(o/(file+'.csv')):
        if r.get('case','K6')=='K6' and int(r['stop'])-int(r['start'])>=16384:
            a.setdefault((tag,int(r['stack_id'])),int(r['start']))
for i in range(6):a['C',i]=a['B',i];a['E',i]=a['D',i]
for i in range(6):
    records=[r for r in bs if r['stack_id']==i]
    scope[i]={k:sorted(set(r[k] for r in records)) for k in ('controller_id','command_bus_id','data_bus_id','tsv_group_id')}
    assert len(scope[i]['controller_id'])==16 and len(scope[i]['data_bus_id'])==32
    scope[i].update(stack_id=i,requests='per-channel',local_state='separate DRAM domain required',bound_addresses={x:a[x,i] for x in 'ABCDE'})
save('multi_stack_resource_map.json',dict(gpu='GPU.shared FIFO, both directions',registry_sha256=sha(o/'stack_resource_registry.json'),stacks=scope,full_joint_timing='NOT_VALIDATED'))
config={};points=[];bud=[];diagnostics=[]
for scene,mul in [('conservative',4),('reference',2),('optimistic',1)]:
    params=dict(grade='SENSITIVITY_ONLY',tCK_ps=ref['timing']['tCK_ps'],nBL=ref['timing']['nBL'],service_multiplier=mul,setup_ck=2*mul,completion_ck=mul,sync_ck=mul,gpu_depth=8,channel_depth=conf['topology']['test_depth'],endpoint_B=16384)
    config[scene]=params
    def fresh():return CommunicationAdapter(registry,params)
    pc=32*1000/(params['tCK_ps']*params['nBL'])
    bud.append(dict(scenario=scene,grade='SENSITIVITY_ONLY',nominal_stack_GBs=ref['external_pin_peak_GBs'],pc_from_rounded_tCK_GBs=pc,shared_service_ceiling_GBs=pc/mul,active_shared_transfers=1,stack_count=6,per_channel_queue=params['channel_depth'],gpu_queue=params['gpu_depth'],endpoint_payload_B=16384))
    for path in 'ABCDE':
        for size in (1,32,33,1024,4096,8192,10240,16384):
            d=fresh()
            finish=d.submit_transfer('x',path,a[path,0],size,16,'to_gpu' if path=='A' else None)
            d.advance_system_time(finish-1);assert not d.poll_completed_transfers()
            d.advance_system_time(finish);r,=d.poll_completed_transfers()
            assert not d.poll_completed_transfers() and r['wire_B']==r['logical_B']+r['pad_B']+r['meta_B']
            assert finish==sum(r[k+'_ps'] for k in ['queue','setup','transfer','completion','sync'])
            points.append(dict(scenario=scene,**r))
    for stacks in [2,6]:
        d=fresh();sent=[]
        for i in range(stacks):
            path='BD'[i%2];sent.append(d.submit_transfer(i,path,a[path,i],4096,16))
        assert not d.poll_completed_transfers()
        d.advance_system_time(sent[-1]);rs=d.poll_completed_transfers()
        assert len(rs)==stacks and len(set(r['controller'] for r in rs))==stacks
        assert all(r['finish_ps']==n and r['start_ps']==(sent[i-1] if i else 0) for i,(r,n) in enumerate(zip(rs,sent)))
        engine=EventEngine(set(k for x in rs for k in x['resources']),'SENSITIVITY_ONLY')
        for r in rs:
            cmd=Command('DATA_TRANSFER','LINK',tuple(r['resources']),Fraction(r['finish_ps']-r['start_ps'],1000),r['path'],r['logical_B'],r['wire_B'],'SENSITIVITY_ONLY')
            e=engine.issue(str(r['uid']),cmd,[],[0],0,0)
            assert 1000*e['finish_time_ns']==r['finish_ps'] and 1000*e['queue_time_ns']==r['queue_ps']
        engine.validate(stacks)
        diagnostics.append(dict(scenario=scene,stacks=stacks,records=rs,engine='matching resource reservations'))
    for bychan in [True,False]:
        d=fresh();size=4 if bychan else 8
        for i in range(size):end=d.submit_transfer(i,'B',a['B',0 if bychan else i%6],32,16)
        assert not d.can_accept_transfer('B',a['B',0],32)
        try:d.submit_transfer(30,'B',a['B',0],32,16)
        except BufferError:pass
        else:raise AssertionError()
        d.advance_system_time(end);assert len(d.poll_completed_transfers())==size
        assert d.can_accept_transfer('B',a['B',0],32) and reject(d.advance_system_time,end-1)
        assert reject(d.submit_transfer,0,'B',a['B',0],32,16)
    assert reject(d.can_accept_transfer,'F',a['D',0],4096) and reject(d.can_accept_transfer,'A',a['D',0],32)
    assert reject(d.resolve_stack_address,6<<34) and reject(d.resolve_stack_address,16760832)
    assert reject(d.can_accept_transfer,'D',a['D',0],16385)
    assert all(d.resolve_stack_address(r['base'])['bank_uid']==r['bank_uid'] for r in bs)
save('communication_scenarios.yaml',config)
out('communication_bandwidth_budget.csv',bud);out('communication_latency_sensitivity.csv',points)
save('communication_transfer_model.json',dict(unit='ps',status='SENSITIVITY_ONLY',formula='finish=max(arrival,previous release of every resource)+setup+ceil(payload/32)*burst+header_burst+completion+sync',burst='tCK_ps*nBL*service_multiplier',scope='per-message reservation, hold all resources through sync, one 32B metadata burst, no DRAM array or PIM local service',physical_calibration=None,scenarios=config))
save('multi_stack_interface_tests.json',dict(status='PASS',tests=['6144 addresses','2/6 stack isolation','clock monotonic','causal completion, poll once','overrun refusal, credit recovery','duplicate refusal','path F blocked','wrong die blocked','endpoint oversize','SYS EventEngine replay'],traces=diagnostics,full_timing='NOT_VALIDATED'))
save('shared_link_validation.json',dict(status='PASS',cases=len(diagnostics),GPU_inflight_limit=8,channel_limit=4,serialization='both directions, shared FIFO',wire_conservation=True,queue_origin='arrival, no additive queue charge'))
save('communication_model_validation.json',dict(status='PASS',grade='SENSITIVITY_ONLY',isolated_cases=len(points),timing_evidence='architecture only',hardware='BLOCKED',PIM_local_broadcast_charged=False))
traffic=[]
for case in cases:
    for phase,m in [('Prefill',case['batch']*case['prompt']),('Decode',case['batch'])]:
        for path,kind,n,endpoint,copies in [('B','K',1024,1024,1),('B','V',1024,1024,1),('B','Q',8192,8192,int(phase=='Decode')),('C','ATT out',8192,16384,int(phase=='Decode')),('D','EXP input',4096,4096,1),('E','EXP out',4096,8192,1)]:
            if not copies:continue
            for tasks in ([0,1,8] if path in 'DE' else [1]):
                count=m*tasks
                traffic.append(dict(case=case['case'],phase=phase,steps=1 if phase=='Prefill' else 15,path=path,item=kind,per_token_cold=tasks if path in 'DE' else '',tokens=m,logical_per_item=n,endpoint_per_item=endpoint,messages_per_layer_step=count,logical_B=count*n,endpoint_B=count*endpoint,metadata_B=count*16,pad_B=count*16,wire_B=count*(endpoint+32),physical_copies_per_item=1,local_broadcast_included=False))
out('communication_payloads.csv',traffic)
table('communication_path_inventory.csv','path source target granularity address Normal BaseLogic external DQ TSV local_port buffer control completion status',"""A|GPU or Normal|Normal or GPU|32 B burst|Normal segment|yes|yes|yes|yes|yes|none|controller|RD/WR|return or WR version|LOCAL_SIM_ONLY
B|GPU|ATT|Q 8192 K 1024 V 1024|KV context endpoint|no|candidate|yes|yes|yes|S0 later|endpoint and VTB|request+context+block|endpoint acceptance then separate local commit|CANDIDATE
C|ATT|GPU|16384 FP32|ATT slice endpoint|no|candidate|yes|yes|yes|none|output staging|result+token|GPU visible after sync|CANDIDATE
D|GPU|EXP|4096|ECG endpoint via directory|no|candidate|yes|yes|yes|L32 weights later|task queue|expert and token IDs|enqueue before broadcast|CANDIDATE
E|EXP|GPU|8192 FP32|EXP slice endpoint|no|candidate|yes|yes|yes|none|output staging|completion+ordinal|visible before combine|CANDIDATE
F|EXP weight|GPU|9437184 per expert|EXP Bank|unknown|unknown|unknown|unknown|unknown|denied|unknown|no protocol|unavailable|BLOCKED""")
paths=rows(h/'communication_path_inventory.csv')
out('device_access_permission_matrix.csv',[dict(path=x['path'],source=x['source'],target=x['target'],permission=x['status'],GPU_array_access='only Normal via port 0' if x['path']=='A' else 'DENIED',hardware_verified=False) for x in paths])
out('communication_resource_ownership.csv',[dict(path=r['path'],owner='NONE' if r['path']=='F' else 'GPU.shared + stack controller, CA, PC.DQ/TSV, base, endpoint',accounting='Mode A diagnostic only' if r['path']=='A' else 'unavailable' if r['path']=='F' else 'external only, excludes local array service',scope=r['status']) for r in paths])
