from core import *
from experiments.run_phase_b import simulate,tasks
import expert_sim.memory.local_streaming_backend as local
def expert(d,seq,detail=False,channel=0):
    start=ceil(d.now,PARAM['pu_ps'])*PARAM['pu_ps'];d.advance(start)
    p,t=fixture(sum(map(len,seq)))
    assert p['rate']==32 and p['aggregate']==p['active']*p['rate'] and not p['startup']
    path=D/'expert' if detail else None
    lib.exp_attach(d.base[2]+(channel<<30),start)
    lib.trace_exp(bytes(D/'logs/exp_callbacks.csv') if detail else b'')
    before=d.stats()
    root=local.BASE
    try:
        local.BASE=T/'bridge'
        w,s=simulate(p,t,tasks(seq,[0]*len(seq)),path)
    finally:
        local.BASE=root
        lib.trace_exp(b'')
    end=max(x['end'] for x in w.records)
    d.advance(start+end*PARAM['pu_ps'])
    after=d.drain()
    assert after['completed']-before['completed']==s['returned']==w.expected
    assert after['internal_B']-before['internal_B']==s['physical_weight_payload_bytes']==w.expected*32
    assert after['external_B']==before['external_B'] and s['allocated_peak_bytes']<=p['fifo']
    if detail:
        lines('expert/aux.jsonl',[dict(task=i,worker=b,**e) for i,b,e in w.samples])
        dump('expert/map.json',t.rows[0,0])
    dump('logs/'+d.name+('_ch'+str(channel) if channel else '')+'_expert.json',dict(records=w.records,dispatch=w.dispatch_trace,links=w.fabric.trace,params=p))
    keys='accepted returned macs weight_supply_stall_cycles mac_busy_cycles queue_full_cycles fifo_full_cycles weight_fifo_peak_bytes allocated_peak_bytes outstanding_request_peak'.split()
    return dict(case=d.name,fixture='G4 B L32 E3',tasks=p['tasks'],cycles=end,start_ps=start,finish_ps=d.now,
                workers=sum(x>0 for x in s['bank_bytes']),ecgs=len(set(x['ecg_id'] for x in w.records)),fifo_B=p['fifo'],
                **{k:s[k] for k in keys},domain=after,scope='architectural simulation')
def validate():
    # Check the full single-Expert path, independent of completion order.
    beats={}
    for r in csv.DictReader(open(D/'expert/mac_beat_trace.csv')):
        i=int(r['request_id'])
        assert i not in beats and int(r['elements'])==16
        beats[i]=(int(r['pu_cycle'])*PARAM['pu_ps'],r['operation'],int(r['physical_bank_id']))
    counts=Counter();first={};uids=set()
    mapping=read('expert/map.json')
    with (D/'exp_unified_request_trace.jsonl').open('w') as f:
        for row in csv.DictReader(open(D/'logs/exp_callbacks.csv')):
            r={k:int(v) for k,v in row.items()};i=r['fragment'];mac,op,b=beats.pop(i)
            addr=r['address'];off=addr%(1<<28);bank=off>>24
            base=mapping[op.lower()+'_weight_addresses'][mapping['physical_bank_ids'].index(bank)]
            assert bank==b and base<=off<base+mapping['useful_weight_bytes']//12
            assert owner(addr>>28)==2 and r['uid'] not in uids and ['Gate','Up','Down'][r['matrix']]==op
            assert r['generated_ps']<=r['accepted_ps']<r['issue_ps']<=r['start_ps']<r['complete_ps']<=r['fifo_ps']<=mac
            uids.add(r['uid']);counts[op]+=1
            r.update(op=op,mac_ps=mac,physical_bank=addr>>24)
            first.setdefault(op,r)
            f.write(json.dumps(r,separators=(',',':'))+'\n')
    assert not beats and len(uids)==294912 and set(counts.values())=={98304}
    events=[json.loads(x) for x in open(D/'expert/aux.jsonl')]
    def key(x):return x['worker'],x['tile_id'],x['element_id']
    gate={key(x):x['end_cycle'] for x in events if x['operation']=='Gate' and x['resource']=='MAC'}
    silu=[x for x in events if x['resource']=='SiLU']
    assert silu and all(gate[key(x)]<=x['start_cycle'] for x in silu)
    raw=read('logs/E01_expert.json');links=raw['links']
    ready=next(x['end'] for x in links if x['operation']=='input_broadcast')
    assert ready*PARAM['pu_ps']<=first['Gate']['mac_ps']
    output=max(x['end'] for x in links if x['operation']=='output_collection')
    assert output==raw['records'][0]['end']
    dump('exp_dependency_validation.json',dict(status='PASS',input_ready_cycle=ready,output_endpoint_cycle=output,first=first,
        requests=counts,SiLU_checks=len(silu),first_SiLU=silu[0],fifo_limit_B=P['fifo'],early_consumption=0))
if __name__=='__main__':
    tests=[]
    for name,seq in [('E01',[[0]]),('E02',[[0],[0]]),('E03',[[0,1,2,3]]),('E_limit',[[0]])]:
        result=expert(Domain(name,slow_exp=name=='E_limit'),seq,name=='E01')
        tests.append(result);print(name,result['cycles'],result['domain']['completed'],flush=True)
    assert tests[-1]['cycles']>tests[0]['cycles'] and tests[-1]['weight_supply_stall_cycles']>tests[0]['weight_supply_stall_cycles']
    assert tests[2]['ecgs']==4 and tests[2]['workers']==16
    table('exp_unified_supply_results.csv',[dict(**{k:v for k,v in x.items() if k!='domain'},**{'dram_'+k:v for k,v in x['domain'].items()}) for x in tests])
    validate()
