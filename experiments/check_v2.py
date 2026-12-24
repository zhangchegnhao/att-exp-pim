"""Audit on-disk V2 tables and replay byte, timing and port invariants."""
import sys,csv,json
from pathlib import Path
from collections import Counter,defaultdict
from PIL import Image
from pareto import frontier
root=Path(sys.argv[1])
data=json.loads((root/'summary.json').read_text())
runs={r['experiment_id']:r for r in data['runs']}
assert len(runs)==len(data['runs'])
def read(f):
    with f.open() as fp:
        yield from csv.DictReader(fp)
assert [x['experiment_id'] for x in frontier([r for r in runs.values() if r['group']=='design_pool'])]==data['pareto']
for r in runs.values():
    if r['status']!='PASS':
        assert r['status']=='DEADLOCK' and "metrics" not in r
        continue
    m=r['metrics']
    assert m['input_operand_consumed_bytes']==6291456
    assert m['weight_read_bytes']==9437184 and m['useful_mac_operations']==4718592
    assert m['final_output_collection_bytes']==8192 and m['z_down_read_bytes']==3145728
    assert m['total_buffer_bytes']==m['total_input_storage_bytes']+4*(m['activation_buffer_budget_bytes']+m['z_buffer_capacity_bytes']+m['output_buffer_budget_bytes'])+m['bg_scratch_bytes']
    assert m['total_storage_bytes']==m['total_buffer_bytes']+m['explicit_register_bytes']+m['communication_fifo_bytes']
    assert m['input_peak_service_bytes']<=m['input_network_bw']
    assert m['buffer_allocated_bytes_at_end_per_bank']==0
    assert m['total_cycles']==m['exposed_communication_cycles']+m['zero_bus_cycles']
    assert m['activation_buffer_allocated_peak_bytes']<=m['activation_buffer_budget_bytes']
    assert m['output_buffer_budget_bytes']==m['output_tile']*4*m['output_count']
for name in set(r['group'] for r in runs.values())|{'resource_summary','pareto_candidates'}:
    keys=[]
    for row in read(root/(name+'.csv')):
        key=row['experiment_id']
        keys.append(key)
        assert row['status']==runs[key]['status']
        for k,v in runs[key].get('metrics',{}).items():
            assert row[k]==('' if v is None else str(v)),(key,k)
    assert set(keys)==(set(runs) if name=='resource_summary' else set(data['pareto']) if name=='pareto_candidates' else {k for k,v in runs.items() if v["group"]==name})
print("PASS",Counter(r["status"] for r in runs.values()),'Pareto',len(data['pareto']))
for f in sorted((root/'traces').iterdir()):
    m=runs[f.name]['metrics']
    live={}
    for e in read(f/'buffer_trace.csv'):
        live[e['bank_id'],e['buffer_name']]=int(e['allocated_bytes'])
        assert 0<=int(e['occupied_bytes'])<=int(e['allocated_bytes'])<=int(e['capacity_bytes'])
        assert int(e['allocated_bytes'])==int(e['occupied_bytes'])+int(e['reserved_bytes'])
    assert live and not any(live.values())
    used=Counter()
    for e in read(f/'input_access_trace.csv'):
        b=int(e['bank_id'])
        assert int(e['offset_bytes'])==used[b]%4096
        assert int(e['ready_cycle'])<=int(e['start_cycle'])
        assert int(e["weight_row"])==b*192+int(e["element_id"])
        used[b]+=int(e['bytes'])
    assert list(used.values())==[1572864]*4
    load=Counter()
    sent=Counter()
    for e in read(f/'input_network_trace.csv'):
        load[int(e['start_cycle'])]+=int(e['bytes'])
        for b in e['receivers'].split(','):
            assert sent[b]%4096==int(e['offset_bytes'])
            sent[b]+=int(e['bytes'])
    assert max(load.values(),default=0)<=m["input_network_bw"]
    assert sum(load.values())==m['input_network_payload_bytes']
    assert sum(sent.values())==m['input_logical_delivery_bytes']
    busy=set()
    z=Counter()
    for r in read(f/'zbuffer_access_trace.csv'):
        z[r['operation']]+=int(r['bytes'])
        if m['z_physical_ports']:
            key=(r['bank_id'],r['partition'],r['start_cycle'],r['kind'] if m['z_organization']=='Z2' else '')
            assert key not in busy
            busy.add(key)
            assert int(r['bytes'])<=m['z_buffer_read_bandwidth']//m['z_buffer_partition_count']
    assert z['down_read']==3145728 and z['local_write']==1536
    end=Counter()
    macs=0
    for e in read(f/'event_trace.csv'):
        if e['resource']=='MAC':
            assert int(e['start_cycle'])>=end[e['bank_id']]
            end[e['bank_id']]=int(e['end_cycle'])
            macs+=int(e['useful_macs'])
    assert macs==4718592
    last=total=0
    for c in read(f/'communication_trace.csv'):
        assert last<=int(c['start_cycle'])
        last=int(c['end_cycle'])
        if c['operation']=='output_collection':
            total+=int(c['payload_bytes'])
    assert total==8192 and last==m['total_cycles']
    print("PASS trace",f.name,last)
images=sorted((root/'figures').glob('*.png'))
assert len(images)==12
for path in images:
    with Image.open(path) as im:
        im.verify()
print('PASS 12 PNG')
