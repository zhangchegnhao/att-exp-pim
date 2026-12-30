"""Independent checks on the selected mapper, port limits and saved outputs."""
from core import *
def audit():
    d=Domain('check')
    addrs=[b*2**24+off for b in range(1024) for off in (0,32,1024,2**24-32)]
    n=len(addrs)
    vals=(I*(7*n))()
    lib.decode_many.argtypes=[C.c_void_p,I,C.POINTER(L),C.POINTER(I)]
    lib.decode_many(d.handle,n,(L*n)(*addrs),vals)
    for i,a in enumerate(addrs):
        r=decode(a)
        assert [r[k] for k in 'channel_id pseudo_channel_id rank_id bank_group_id bank_id row column'.split()]==vals[i*7:i*7+7]
    assert len(set(zip(*[iter(vals)]*7)))==n
    # Same line, two writes plus RAW, spanning both column and row changes.
    r=d.batch([(0,0,True,32),(0,0,True,32),(0,0,False,32),(0,1024,False,32)])
    assert [x['version'] for x in r]==[1,2,2,0]
    assert all(x['visible_ps']<=y['issue_ps'] for x,y in zip(r,r[1:]))
    assert d.drain()['PRE']==1
    # Track local service intervals independently from the PU logs.
    ends={};seen=Counter();peak=Counter();uids=set()
    for file in ['att','exp']:
        for line in open(D/(file+'_unified_request_trace.jsonl')):
            item=json.loads(line);test=item.get('case','E01')
            bank=item.get('physical_bank',item.get('bank'))
            addr=item['address']
            assert bank==addr>>24 and owner(addr>>28)==(1 if file=='att' else 2)
            start=item['start_ps'];end=item.get('end_ps',item.get('complete_ps'))
            assert end-start==(1000 if file=='exp' else (8000 if test=='D04' else 4000))
            assert (test,item['uid']) not in uids
            uids.add((test,item['uid']))
            port=(test,bank if file=='exp' else bank//16)
            ends.setdefault(port,[]).append((start,end))
            seen[test]+=1
    concurrency=Counter()
    for k,spans in ends.items():
        prev=0
        for x,y in sorted(spans):
            assert x>=prev;prev=y
            if k[0]=='E01':
                key=(k[1]//4,x);concurrency[key]+=1
    assert max(concurrency.values())<=P['active']
    for row in getcsv('att_unified_supply_results.csv')+getcsv('exp_unified_supply_results.csv')[:1]:
        assert int(row['dram_completed'])==seen[row['case']]
    for mode in ['token','layer']:
        events=[json.loads(x) for x in open(D/('cross_'+mode+'_resource_trace.jsonl'))]
        last=refs=0
        for i,e in enumerate(events):
            assert last==e['start_ps']<e['finish_ps'] and e['refresh']>=refs and not e['pending']
            assert e['accepted']==e['completed']
            last=e['finish_ps'];refs=e['refresh']
            if e['op']=='EXP Die':
                assert events[i-1]['op']=='GPU-EXP' and events[i+1]['op']=='EXP-GPU'
                assert events[i+1]['start_ps']==e['detail']['finish_ps']
            if e['op'].startswith('Normal'):
                assert decode(e['detail']['address'])['channel_id']==e['layer']
    dump('independent_checks.json',dict(status='PASS',native_vectors=n,aliases=0,versions=r,full_traces=dict(seen),
        local_overlaps=0,peak_E01_BG_grants=max(concurrency.values()),serial_edges=True))
    compare='''address_checks.json independent_checks.json channel_die_mapping.csv controller_binding.csv resource_sharing_matrix.csv
resource_instance_registry.json heterogeneous_stack_topology.yaml unified_backend_config.yaml
att_unified_request_trace.jsonl att_unified_supply_results.csv att_dependency_validation.json logs/D02_pu.jsonl logs/D02_map.json
exp_unified_request_trace.jsonl exp_unified_supply_results.csv exp_dependency_validation.json expert/mac_beat_trace.csv expert/aux.jsonl
write_visibility_tests.csv read_after_write_validation.json kv_append_visibility_trace.jsonl
cross_domain_resource_tests.csv resource_isolation_validation.json resource_arbitration_validation.json
shared_resource_contention_trace.jsonl internal_external_traffic_tests.json cross_layer_resource_trace.jsonl
cross_token_resource_trace.jsonl unified_persistent_state_tests.json unified_clock_validation.json
double_accounting_validation.json b0/regression_results.json b0/experiment_status.csv'''.split()
    ref=D.parent/os.environ.get('COMPARE_WITH','run01')
    if ref!=D and ref.is_dir():
        def digest(path):
            return sha(path)
        a={x:digest(D/x) for x in compare};b={x:digest(ref/x) for x in compare}
        dump('replay_comparison.json',dict(status='PASS' if a==b else 'FAIL',batch=D.name,reference=ref.name,
                matches=sum(a[k]==b[k] for k in a),this_batch=a,other_batch=b))
        assert a==b,[k for k in a if a[k]!=b[k]]
if __name__=='__main__':audit()
