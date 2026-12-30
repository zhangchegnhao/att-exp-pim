import ctypes
from contracts import *
from resources import fixture
from experiments.run_phase_b import simulate,tasks
import expert_sim.memory.local_streaming_backend as local
def one(name,seq,delay=None,detail=False):
    p,t=fixture(sum(map(len,seq)))
    path=D/'exp_events' if detail else None
    root=local.BASE
    if delay is not None:
        local.BASE=T/'probe'
        ctypes.CDLL(str(local.BASE/'ramulator_bridge/libdie.so')).set_probe_delay(delay)
    try:w,s=simulate(p,t,tasks(seq,[0]*len(seq)),path)
    finally:local.BASE=root
    s={k:v for k,v in s.items() if k not in ('wall_s','peak_RSS_KiB')}
    dump('logs/'+name+'.json',dict(params=p,stats=s,records=w.records,dispatch=w.dispatch_trace,links=w.fabric.trace))
    if detail:
        lines('exp_events/aux.jsonl',[dict(task=i,physical_bank=b,**e) for i,b,e in w.samples])
        dump('exp_events/map.json',t.rows[0,0])
    assert s['physical_weight_payload_bytes']==s['returned']*p['gran'] and s['allocated_peak_bytes']<=p['fifo']
    return dict(case=name,status='PASS',scope='Balanced G4 E3 L32 local',injection_cycles=delay,tasks=p['tasks'],
        cycles=max(x['end'] for x in w.records),pu_ps=local.PARAM['pu_ps'],limit_B=p['fifo'],generated=w.expected,pending=0,
        internal_write_B='N/A',external_weight_B=0,rejected_attempts='N/A',**s)
def audit():
    path=D/'exp_events'
    def rows(kind):
        with (path/(kind+'_trace.csv')).open() as f:yield from csv.DictReader(f)
    by={}; cnt=Counter();first={}
    for r in rows('weight_request'):
        i=int(r['request_id']);a=int(r['physical_address']);t=int(r['accepted_ps'])
        q=request(i,'expert0','EXP_WEIGHT_READ',a,int(r['earliest_issue_ps']))
        assert q.arrival_time<=t and q.bank_group_id*4+q.bank_id==int(r['physical_bank_id']) and i not in by
        by[i]=[t,r['matrix_type'],0];cnt[r['matrix_type']]+=1
    for r in rows('weight_completion'):
        rec=by[int(r['request_id'])]
        assert len(rec)==3 and rec[0]<=int(r['command_issue_ps'])<=int(r['completion_ps'])
        rec.append(int(r['completion_ps']))
    for r in rows('mac_beat'):
        rec=by[int(r['request_id'])]
        assert rec[3]<=int(r['pu_cycle'])*local.PARAM['pu_ps'] and rec[1]==r['operation']
        rec[2]+=int(r['elements'])
        first.setdefault(rec[1],r)
    assert len(by)==read('logs/exp_single.json')['stats']['accepted'] and all(r[2]==16 for r in by.values())
    assert set(cnt)=={'Gate','Up','Down'}
    dump('exp_events/verified.json',dict(status='PASS',requests=cnt,first_MAC=first,early_consume=0))
if __name__=='__main__':
    out=[one('exp_single',[[0]]),one('exp_repeat',[[0],[0]]),one('exp_multi',[[0,1,2,3]]),
         one('exp_instrumented',[[0]],0,True),one('exp_delayed',[[0]],9)]
    assert read('logs/exp_single.json')==read('logs/exp_instrumented.json')
    assert out[-1]['cycles']>out[0]['cycles'] and out[-1]['weight_supply_stall_cycles']>out[0]['weight_supply_stall_cycles']
    table('expert_supply_tests.csv',out)
    audit()
