from base3 import *
from communication_adapter import CommunicationAdapter
from gpu_adapter import GPUModel
from framework import EventEngine,Command
from fractions import Fraction
cfg=get('communication_scenarios.yaml')['reference']
reg=read(o/'stack_resource_registry.json')
targets=get('multi_stack_resource_map.json')['stacks']
ledger=CommunicationAdapter(reg,cfg)
events=[]
def send(uid,path,address,size,direction=None):
    end=ledger.submit_transfer(uid,path,address,size,16,direction)
    ledger.advance_system_time(end)
    r,=ledger.poll_completed_transfers()
    assert r['start_ps']>=r['arrival_ps'] and r['finish_ps']>r['start_ps']
    events.append(r)
    return r
for st in range(6):
    a=targets[str(st)]['bound_addresses']
    assert reject(ledger.submit_transfer,'invalid','B',a['B'],8192,16,'to_gpu')
    for d in ['to_gpu','to_stack']:send(f'A{st}{d}','A',a['A'],4096,d)
    for key,n in [('Q',8192),('K',1024),('V',1024)]:send(key+str(st),'B',a['B'],n)
    # Endpoint handoff only. No PU execution duration is inferred between direction tests.
    send('output'+str(st),'C',a['C'],16384)
rec=get('prefill_pim_multitoken_validation.json')['returned']
directory={int(x['expert_id']):x for x in rows(o/'expert_directory.csv') if x['layer_id']=='0'}
assert len({(x['token'],x['position']) for x in rec})==16
lookup={}
for x in sorted(rec,key=lambda r:r['task']):
    addr=json.loads(directory[x['expert']]['gate_weight_addresses'])[0]
    r=send('in'+str(x['task']),'D',addr,4096)
    lookup[x['task']]=(addr,r['finish_ps'])
for x in rec:
    addr,ready=lookup[x['task']]
    r=send('out'+str(x['task']),'E',addr,8192)
    assert ready<=r['arrival_ps']
assert all(abs(sum(x['weight'] for x in rec if x['token']==i)-1)<1e-6 for i in range(2))
assert sum(x['wire_B'] for x in events)==sum(x['logical_B']+x['meta_B']+x['pad_B'] for x in events)
for row in rows(h/'communication_payloads.csv'):
    assert int(row['wire_B'])==int(row['messages_per_layer_step'])*(int(row['endpoint_per_item'])+32)
    if row['path'] in 'CE':assert int(row['endpoint_B'])==2*int(row['logical_B'])
save('endpoint_byte_checks.json',dict(status='PASS',messages=len(events),direction_counts=Counter(r['path'] for r in events),scope='independent endpoint transaction replay. NO PU duration or model latency',physical_B=sum(x['wire_B'] for x in events)))
out('endpoint_message_checks.csv',[{k:r[k] for k in ['uid','path','direction','stack','address','logical_B','wire_B','meta_B','pad_B']} for r in events])
# Avoid duplicate GPU cache keys across phases, dimensions and accumulation modes.
from gpu_adapter import key
r=rows(h/'gpu_operator_measurements.csv')
assert len({key(x) for x in r})==len(r)
assert all(reject(GPUModel([]).command,x) for x in r)
assert not rows(h/'gpu_latency_lookup_table.csv')
print('Mode A rejects every missing measurement; endpoint checks passed.')
