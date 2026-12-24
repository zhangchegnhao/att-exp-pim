from expert_sim.memory.local_streaming_backend import *
from .v3_common import *
from collections import Counter,defaultdict
import sys
def records(path):
    with path.open() as f:yield from csv.DictReader(f)
def audit(path,p,ids):
    # Reconstruct independent open intervals from the actual command log.
    state={};previous={};last={};acts=[];ref=0;blocked=0;epochs=defaultdict(list)
    for v in records(path/'dram_command_trace.csv'):
        t=int(v['dram_cycle']);b=int(v['bg'])*4+int(v['bank_id']);op=v['command']
        assert t>=blocked
        if op=='ACT':
            assert b not in state and t>=last.get(b,-100)+19 and t>=previous.get(b,-100)+63
            for u,k in acts[-4:]:assert t-u>=(4 if k//4==b//4 else 2)
            if len(acts)>=4:assert t-acts[-4][0]>=39
            acts.append((t,b));previous[b]=t
            state[b]=[(t+19)*769+1000*p['startup'],int(v['row']),10**18]
            epochs[b].append(state[b])
        elif op=='PRE':
            assert t>=previous[b]+45
            state.pop(b)[2]=t*769;last[b]=t
        elif op=='REFab':
            assert not state and t>=max(last.values(),default=-100)+19
            ref+=1
            if ref%2==0:blocked=t+456
    assert ref%2==0
    if p['model']=='M0':return
    req={int(r['request_id']):r for r in records(path/'weight_request_trace.csv')}
    progress=Counter();by=defaultdict(Counter);cursor=Counter()
    for v in records(path/'local_weight_transfer_trace.csv'):
        t,b,r,offset,n,j=map(int,[v[k] for k in ['pu_cycle','physical_bank','row','byte_offset','bytes','request_id']])
        while epochs[b][cursor[b]][2]<=t*1000:cursor[b]+=1
        start,row,end=epochs[b][cursor[b]]
        assert row==r and t*1000>=start and (t+1)*1000<=end
        assert int(req[j]['physical_address'])+progress[j]==(b<<24)+1024*r+offset
        progress[j]+=n;by[t,b//4][b]+=n
    assert set(progress)==set(req) and set(progress.values())=={p['gran']}
    for v in by.values():assert len(v)<=p['active'] and max(v.values())<=p['rate'] and sum(v.values())<=p['aggregate']
    seen=Counter()
    for v in records(path/'mac_beat_trace.csv'):
        j=int(v['request_id'])
        assert seen[j]==int(v['global_column'])-int(req[j]['column_start'])
        seen[j]+=int(v['elements'])
    assert all(seen[j]==int(v['column_count']) for j,v in req.items())
def micro(name,ids=(0,),sequence=((0,1024),),D=None,**params):
    p=settings(**{'lanes':64,**params})
    total=sum(n for a,n in sequence)*len(ids)
    path=D/'micro'/name if D else None
    x=Channel(p,ids,total//p['gran'],path)
    try:
        for addr,size in sequence:
            for j,b in enumerate(ids):x.submit(j,size//2,(b<<24)+addr)
            mask=0
            while mask!=(1<<len(ids))-1:
                done=x.step(1000000)
                assert done and not done&mask
                mask|=done
        k=x.stats()
    finally:x.close()
    assert k['physical_weight_payload_bytes']==total==2*k['macs'] and k['accepted']==k['issued']==k['returned']
    if path:audit(path,p,ids)
    t=x.now
    return dict(case=name,**p,**k,total_cycles=t,useful_weight_bytes=total,physical_ids=ids,
          effective_weight_bandwidth_per_bank=[v/t for v in k['bank_bytes']],
          effective_weight_bandwidth_per_bg={g:sum(v for b,v in zip(ids,k['bank_bytes']) if b//4==g)/t for g in set(b//4 for b in ids)},
          channel_GBs=total/t,command_slots=k['act_count']+k['pre_count']+k['refresh_count']+(k['issued'] if not p['rate'] else 0),
          row_switch_count=k['row_conflict_count'],fifo_backpressure_cycles=k['fifo_full_cycles']+k['queue_full_cycles'],
          aggregate_bandwidth_utilization=total/(t*sum(min(p['aggregate'],ids_per*p['rate']) for ids_per in Counter(b//4 for b in ids).values())) if p['rate'] else None)
def run(D):
    q=[]
    def case(name,*args,**kw):
        r=micro(name,*args,D=D,**kw);q.append(r);print(name,r['total_cycles'],r['act_count'],r['pre_count'],r['refresh_count'],r['channel_GBs'],r['concurrent_streaming_bank_count']);return r
    for rate in [4,8,16,32,64,128]:
        r=case('MB1_'+str(rate),rate=rate)
        assert r['local_transfer_cycles']*rate==1024
    assert case('MB2',sequence=[(0,8192)])['act_count']==8
    assert case('MB3',sequence=[(j%2*1024,32) for j in range(16)])['pre_count']==15
    for name,ids in [('MB4',[0,1,2,3]),('MB5',[0,4,8,12])]:
        for m in ['M0','M1','M2']:case(name+'_'+m,ids,[(0,8192)],model=m,active=2)
    assert case('MB6',fifo=64,lanes=1)['fifo_backpressure_cycles']>0
    assert case('MB7',sequence=[(0,32768)],rate=4)['refresh_count']>=2
    for n in [1,2,4]:
        case('MB8_'+str(n),[0,1,2,3],model='M2',active=n,aggregate=48)
    save(D/'local_streaming_microbenchmarks.csv',q)
    save(D/'dram_model_assumptions.csv',[dict(parameter=k,value=v,source=s,location=l) for s,l,pairs in [
      ('SOURCE_DERIVED','AttAcc src/dram/impl/HBM3-PIM.cpp:297-500',dict(tCK_ps=769,nRCD=19,nRP=19,nRAS=45,nRC=63,nRRDS=2,nRRDL=4,nFAW=39,nREFI=5070,nRFC=456,nCCDS=2,nCCDL=4)),
      ('CALIBRATED_PROXY','V3 B4/B5 and native calibration',dict(M0='RD 32B CL+BL, one issue per channel',PB='2 banks',AB='64 banks',SB='16 banks')),
      ('MODEL_ASSUMPTION','configs/expert_internal_bandwidth.yaml and ramulator_bridge/ecg.cpp',dict(PU_ps=1000,local_B_per_cycle='4/8/16/32/64/128',local_gran_B='16/32/64',startup_pu='0/4/16',local_latency_pu=1,active_per_BG='1/2/4',aggregate='per BG, round robin',refresh='PRE each, 2 REFab',fifo='credit at admission, slot released after last MAC')),
      ('UNKNOWN','no physical calibration',dict(internal_wire_GBs='UNKNOWN',power_W='UNKNOWN',die_capacity='UNKNOWN'))] for k,v in pairs.items()])
if __name__=='__main__':run(Path(sys.argv[1]))
