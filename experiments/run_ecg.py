from .run_v31_bandwidth import *
from expert_sim.computing_group import *
from itertools import product
from statistics import mean

def validate_map(p,members,lib,d):
    loc=Placement(p,members)
    seen=np.zeros((3,768*2048),dtype=np.uint8)
    aa=[];owner=[]
    for b,op,r,lo,hi,a in loc.fragments():
        j=['Gate','Up','Down'].index(op)
        k=r*(768 if j==2 else 2048)
        seen[j,k+lo:k+hi]+=1
        aa.append(np.arange(a,a+(hi-lo)*2,32,dtype=np.int64))
        owner.extend([members[b]]*len(aa[-1]))
    a=np.concatenate(aa)
    assert np.all(seen==1) and np.unique(a).size==a.size==294912
    decoded=np.empty((len(a),7),dtype=np.int32)
    lib.decode_many(d,len(a),C.c_void_p(a.ctypes.data),C.c_void_p(decoded.ctypes.data))
    assert not decoded[:,:3].any() and np.array_equal(decoded[:,3]*4+decoded[:,4],owner)
    assert np.array_equal(decoded[:,5],a>>10&16383) and np.array_equal(decoded[:,6],a>>5&31)
    return len(a)
def validate(D):
    import torch
    from tests.test_expert_validation import tensors
    from functional.expert_validation import layout_a,layout_b,swiglu
    x,g,u,dn=[v.half().float() for v in tensors()]
    def mid(g,u):
        return (torch.nn.functional.silu((g@x).half().float())*(u@x).half().float()).half().float()
    ref=dn@mid(g,u)
    lib,d=bridge()
    records=[]
    for l,pl in product('AB',TOPO['placements']):
        ids=TOPO['placements'][pl];n=len(ids)
        p=settings(layout=l,placement=pl)
        count=validate_map(p,ids,lib,d)
        m=Placement(p,ids)
        z=[mid(g[slice(*b.gate_rows)],u[slice(*b.up_rows)]) for b in m.maps]
        actual=sum(dn[:,slice(*b.down_cols)]@v for v,b in zip(z,m.maps)) if l=='A' else torch.cat([dn[slice(*b.down_rows)]@torch.cat(z) for b in m.maps])
        err=float((actual-ref).norm()/ref.norm())
        assert err<0.001 and torch.allclose(actual,ref,rtol=.01,atol=.005)
        assert torch.allclose((layout_a if l=='A' else layout_b)(x,g,u,dn,banks=n,dtype=torch.float16),ref.half(),rtol=.02,atol=.02)
        small={**p,'hidden':136,'intermediate':72}
        w=World(small,make_config(small,n));k=w.drive()
        records.append(dict(placement=pl,layout=l,physical_ids=ids,transactions=count,relative_error=err,macs=4718592,tail_replay_macs=k['macs'],status='PASS'))
    save(D/'ecg_functional_validation.csv',records)
    print('PASS functional and C++ decoding',len(records))
def allocation(p,n,lib,d):
    r=capacity(p,n)
    ranges=[]
    gu,down=shape(p,n)
    for slot in range(r['experts_per_ecg']):
        loc=Placement(p,list(range(n)),slot)
        for b,start in enumerate(loc.bases):
            for off,size in [(0,gu),(gu,gu),(2*gu,down)]:
                a=start+off;end=a+size
                assert a%1024==0 and end<=b*2**24+r['available_per_bank']
                ranges.append((a,end))
    ranges.sort()
    assert all(b<=c for (_,b),(c,_) in zip(ranges,ranges[1:]))
    aa=np.array([x for a,b in ranges for x in [a,b-32]],dtype=np.int64)
    out=np.empty((len(aa),7),dtype=np.int32)
    lib.decode_many(d,len(aa),C.c_void_p(aa.ctypes.data),C.c_void_p(out.ctypes.data))
    assert np.all(out[:,3]*4+out[:,4]==aa>>24)
    return dict(**r,layout=p['layout'],verified_matrix_ranges=len(ranges),eight_tasks_feasible=r['experts_per_8banks']>=8)
def check_links(rows):
    free=Counter()
    for r in rows:
        assert r['start']>=max(free[r['link']],r['ready']) and r['bytes']>0
        free[r['link']]=r['end']
def measure(job):
    D,name,p,trace=job
    groups=partition(p);n=len(groups[0]);banks=sum(map(len,groups))
    cfg=make_config(p,n)
    path=D/'traces'/name if trace else None
    w=World(p,cfg,path);k=w.drive();duration=w.q.now
    links=w.fabric.trace
    check_links(links)
    times=sorted(w.records,key=lambda r:r['task'])
    assert [v['task'] for v in times]==list(range(p['tasks']))
    for j,group in enumerate(groups):
        seq=[r for r in times if r['ecg_id']==j]
        assert all(r['end']==v['start'] for r,v in zip(seq,seq[1:]))
    if path:
        save(path/'mac_event_trace.csv',[e for s in w.tasks for e in s.events])
        save(path/'buffer_trace.csv',[dict(task=s.tid,**v) for s in w.tasks for b in s.states for v in b.trace])
        save(path/'expert_task_trace.csv',times)
        for x,label in [(True,'inter'),(False,'intra')]:
            subset=[v for v in links if (v['link']=='X')==x]
            if subset:save(path/(label+'_bg_communication_trace.csv'),subset)
    def cost(x,key,op=None):
        return sum(v[key] for v in links if (v['link']=='X')==x and (op is None or v['operation']==op))
    bg=sorted(set(v//4 for v in w.members))
    bgs=len(bg)
    logical=sum(v['gather']+v['reduction'] for v in times)
    if n>1 and p['layout']=='B':assert cost(True,'bytes','all_gather')==sum((len(set(i//4 for i in r['banks']))-1)*p['intermediate']*2 for r in times)
    # Per-BG staging pool: 4 independent 512 B endpoint slices plus
    # 64 B gather staging per group. Tasks cannot overlap within one group.
    private=banks*(cfg.buffer['z_bytes']+8+128+(cfg.buffer['input_bytes'] if p['input']=='I0' else 0)+(256 if p['input']=='I3' else 0))
    shared=len(groups)*(0 if p['input']=='I0' else cfg.buffer['input_bytes'])
    reduction=(n-1)*64*len(groups) if p['layout']=='A' else 0
    staging=2112*bgs
    regs=banks*(4+2+2+2*(ceil(64/p['ii'])+2*ceil(4/p['ii']))+8*p['fifo']//p['gran'])
    budget=private+shared+reduction+staging+regs+p['fifo']*banks
    width=sum(min(p['aggregate'],p['rate']*c) for c in Counter(i//4 for i in w.members).values())
    commands=k['act_count']+k['pre_count']+k['refresh_count']+(0 if width else k['issued'])
    assigned=[dict(ecg_id=j,physical_bank_ids=g,physical_bg_ids=[v//4 for v in g],physical_channel_ids=[0]*len(g),banks_per_expert=n,weight_layout=p['layout'],input_organization=p['input'],interconnect_scope='local+BG+fabric' if len(set(v//4 for v in g))>1 else 'local+BG',resident_expert_ids=list(range(j,p['tasks'],len(groups)))) for j,g in enumerate(groups)]
    detail=dict(case=name,params=p,groups=assigned,tasks=times,channel=k,link_bytes={str(g):sum(r['bytes'] for r in links if r['link']==g) for g in bg+['X']})
    (D/'cases').mkdir(exist_ok=True);dump(D/'cases'/(name+'.json'),detail)
    cycles=[v['end'] for v in times]
    r=dict(case=name,**p,**k,banks_per_expert=n,physical_placement=w.members,mac_lanes_per_bank=p['lanes'],total_assigned_mac_lanes=n*p['lanes'],
       physical_mac_lanes=banks*p['lanes'],expert_total_cycles=duration if p['tasks']==1 else None,elapsed_time_ns=duration,useful_mac_operations=k['macs'],
       mac_arithmetic_utilization=k['macs']/(duration*banks*p['lanes']),bank_synchronization_wait_cycles=sum(t['sync'] for t in times)+k['barrier'],
       logical_intermediate_bytes=logical,intra_bg_communication_bytes=cost(False,'bytes'),inter_bg_communication_bytes=cost(True,'bytes'),
       intra_gather_bytes=cost(False,'bytes','all_gather'),inter_gather_bytes=cost(True,'bytes','all_gather'),
       intra_reduction_bytes=cost(False,'bytes','reduction_input'),inter_reduction_bytes=cost(True,'bytes','reduction_input'),
       communication_transactions=len(links),link_bytes=detail['link_bytes'],intra_bg_busy_cycles=cost(False,'busy'),inter_bg_busy_cycles=cost(True,'busy'),
       weight_fifo_budget_bytes=banks*p['fifo'],private_buffer_budget_bytes=private,shared_buffer_budget_bytes=shared+reduction+staging,
       register_bytes=regs,reduction_scratch=reduction,fp32_adders=64 if reduction else 0,total_resource_budget=budget,
       total_expert_tasks=len(times),makespan=duration,expert_throughput=1e9*len(times)/duration,
       mean_expert_latency=mean(cycles),maximum_expert_latency=max(cycles),task_latencies=cycles,
       dram_command_utilization=commands/(duration*1000//769),local_weight_bandwidth_utilization=k['physical_weight_payload_bytes']/(duration*width) if width else None,
       intra_bg_communication_utilization=cost(False,'busy')/(duration*bgs),inter_bg_communication_utilization=cost(True,'busy')/duration,
       resource_contention_cycles=w.fabric.wait+k['arbitration_wait'],fabric_wait=w.fabric.wait,queue_wait_cycles=sum(t['queue_wait'] for t in times),
       input_network_payload_bytes=k['payload'],input_operand_consumption_bytes=4*p['hidden']*p['intermediate']*p['tasks'],input_broadcast_merge_ratio=1-k['payload']/k['logical'] if k['logical'] else 0,
       initial_input_bytes=0 if p['preloaded'] else p['tasks']*p['hidden']*2,output_bytes=sum(t['output_bytes'] for t in times),
       buffer_stall_cycles=sum(b.wait['output']+b.wait['activation'] for s in w.tasks for b in s.banks),
       effective_GBs=k['physical_weight_payload_bytes']/duration,status='PASS')
    print(name,duration,round(r['expert_throughput'],2),flush=True)
    return r

MODELS={'RD':('M0',0,0),'L8':('M1',8,4),'L32':('M1',32,4),'L128':('M1',128,4),
        'P8':('M2',8,2),'P32':('M2',32,2),'P128':('M2',128,2)}
BASIC=['G1','G2','G4','G8']
def scenario(key,placement,**kwargs):
    m,r,a=MODELS[key]
    return settings(**dict(dict(placement=placement,model=m,rate=r,active=a,lanes=32,fifo=256,z=64,private=64),**kwargs))
def batch(D,spec,trace=()):
    with Pool(6,maxtasksperchild=3) as pool:
        return pool.map(measure,[(D,k,v,k in trace) for k,v in spec.items()],chunksize=1)
def sweep(D):
    assert (D/'ecg_functional_validation.csv').exists()
    jobs={f'{key}_{pl}':scenario(key,pl) for key,pl in product(MODELS,TOPO['placements'])}
    jobs.update({f'cold_{key}_{pl}':scenario(key,pl,preloaded=False) for key,pl in product(MODELS,BASIC)})
    jobs.update({f'A_{key}_{pl}':scenario(key,pl,layout='A') for key,pl in product(['RD','L8','L32','L128','P32'],BASIC+['G4x2','G4x4'])})
    jobs.update({f'net_{pl}_{a}_{b}':scenario('P32',pl,intra=a,inter=b) for pl in ['G4','G4x2','G4x4','G8'] for a,b in [(4,16),(8,16),(16,16),(32,16),(16,4),(16,8),(16,32)]})
    for key in ['L32','P32']:
        for pl in ['G1','G2','G4']:
            jobs[f'shared_{key}_{pl}']=scenario(key,pl,input='I2-Free',net=64)
    rows=batch(D,jobs,['L32_G4x2','A_P32_G8','RD_G4x4'])
    main=[r for r in rows if r['case'].split('_')[0] in MODELS]
    save(D/'ecg_physical_placement.csv',main)
    save(D/'ecg_granularity_results.csv',[r for r in rows if r['placement'] in BASIC and (r['case'].startswith('cold_') or r in main)])
    save(D/'ecg_layout_comparison.csv',[r for r in rows if r['layout']=='A' or r in main])
    save(D/'ecg_communication_results.csv',[r for r in rows if r['case'].startswith(('net_','shared_'))])
    save(D/'resource_summary.csv',rows)
    lib,d=bridge()
    caps=[allocation(settings(loss=loss,layout=l),n,lib,d) for n,loss,l in product([1,2,4,8],TOPO['loss_percent'],'AB')]
    assert [r['experts_per_ecg'] for r in caps if r['loss_percent']==0 and r['layout']=='B']==[1,3,7,14]
    save(D/'ecg_capacity_results.csv',caps)
    print('PASS A4',len(rows),len(caps))
def concurrent(D):
    assert (D/'ecg_capacity_results.csv').exists()
    jobs={f'multi_{key}_{pl}':scenario(key,pl,tasks=8,preloaded=False) for key,pl in product(MODELS,BASIC)}
    rows=batch(D,jobs,['multi_P32_G8'])
    for r in rows:
        assert r['macs']==8*4718592 and r['output_bytes']==65536 and r['physical_mac_lanes']==256
        assert r['total_expert_tasks']==8 and r['physical_placement']==list(range(8))
    assert any(r['fabric_wait'] for r in rows) and any(r['arbitration_wait'] for r in rows)
    save(D/'ecg_concurrency_results.csv',rows)
    restricted=batch(D,{f'loss50_P32_{pl}':scenario('P32',pl,tasks=4,preloaded=False,loss=50) for pl in BASIC[1:]})
    assert all(v['useful_mac_operations']==4*4718592 for v in restricted)
    save(D/'capacity_matched_four_tasks.csv',restricted)
    print('PASS A5',len(rows))
if __name__=='__main__':globals()[sys.argv[1]](Path(sys.argv[2]))
