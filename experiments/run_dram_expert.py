"""Run one configuration and validate the issue/return/consumption chain."""
import sys, itertools
from collections import defaultdict
from dataclasses import asdict
from expert_sim import ExpertSimulator,load_config
from expert_sim.config import ExpertConfig
from expert_sim.memory import backend
from .v3_common import *

def config(**p):
    opt=yaml.safe_load(Path('configs/expert_pu_v3.yaml').read_text())
    base=opt.pop('baseline')
    c=load_config('configs/expert_pu.yaml' if p.pop('v1',False) else base)
    for k in list(opt):
        if k in p:opt[k]=p.pop(k)
    layout=p.pop('layout','B')
    c.mapping['layout']=layout
    c.buffer['z_bytes']=1536 if layout=='B' else 384
    if 'lanes' in p:
        c.mac['lanes']=p.pop('lanes')
        c.memory['effective_weight_bandwidth_bytes_per_cycle']=2*c.mac['lanes']
    if 'z' in p:
        mode,width=p.pop('z')
        parts=4 if mode=='Z3' else 1
        c.zport.update(port_sharing_mode=mode,partition_count=parts,bytes_per_read_port_per_cycle=width//parts,
                      bytes_per_write_port_per_cycle=width//parts)
    if 'inp' in p:
        mode,bar,bw=p.pop('inp')
        c.input.update(organization=mode,barrier=bar,broadcast_bandwidth_bytes_per_cycle=bw)
    if 'fau' in p:
        lat,si,mi=p.pop('fau')
        c.fau.update(silu_latency_cycles=lat,silu_initiation_interval=si,mul_initiation_interval=mi)
    if 'gate' in p:
        t,g=p.pop('gate')
        c.mapping['gate_up_tile_size']=t
        c.buffer['activation_temp_bytes']=2*t
        c.interconnect['all_gather_group_tiles']=g
    if 'out' in p:
        t,j=p.pop('out')
        c.mapping['down_output_tile_size']=t
        c.buffer.update(output_buffer_count=j,output_buffer_bytes_each=4*t)
        c.pipeline['output_ping_pong']=j==2
    if 'activation' in p:c.buffer['activation_temp_bytes']=p.pop('activation')
    assert not p,p
    return dict(expert=asdict(c),memory=opt)
def execute(job):
    D,name,cfg,detail=job
    folder=D/'traces'/name if detail else None
    c=ExpertConfig(**cfg['expert'])
    opt=cfg['memory'].copy()
    kind=opt.pop('backend')
    zero=opt.pop('zero_bus',False)
    if kind=='ideal':opt.update(slots=0,outstanding=0,queue=0,refresh=False)
    mem=backend(kind,**opt,trace=folder)
    s=ExpertSimulator(c,memory=mem,experiment_id=name,zero_bus=zero)
    try:r=s.run()
    finally:
        if mem:mem.close()
    k=r.metrics
    m=dict(case=name,backend=kind,**opt,**k)
    wall=k['total_cycles'];ps=opt['pu_ps'];ns=wall*ps/1000
    fifo=32*opt['slots']
    # A 64-bit descriptor per reserved entry: 32-bit id, 16-bit fragment
    # index, 8-bit valid length and 8-bit state/consumption. One FP32 acc/PU.
    tags=8*opt['slots']*4
    regs=k['explicit_register_bytes']+tags+(16 if mem else 0)
    budget=k['total_buffer_bytes']+fifo*4
    mac=[e for e in r.events if e['resource']=='MAC']
    done=[max(e['end_cycle'] for e in mac if e['bank_id']==b) for b in s.ids]
    last=defaultdict(list)
    for e in r.events:
        if e['operation']=='MUL' and s.is_b:last['z',s.group_of[e['tile_id']],e['bank_id']].append(e['end_cycle']+int(not s.zports.ideal))
        if e['operation']=='Down':last['y',e['tile_id'],e['bank_id']].append(e['end_cycle'])
    skews=[ [max(last[op,g,b]) for b in s.ids] for op,ng in [('z',len(s.groups) if s.is_b else 0),('y',len(s.out_tiles))] for g in range(ng)]
    gap=[b['end_cycle']-a['end_cycle'] for j in s.ids for a,b in itertools.pairwise([e for e in mac if e['bank_id']==j and e['operation']!='Down'])]
    comm=sum(e['start_cycle']-e['ready_cycle'] for e in r.communication)
    m.update(status='PASS',total_execution_cycles=wall,pu_cycles=wall,elapsed_time_ns=ns,global_time_ps=wall*ps,
             pu_clock_period_ps=ps,dram_clock_period_ps=769 if mem else None,dram_cycles=wall*ps//769 if mem else None,
             physical_mac_lanes=s.peak,mac_busy_cycles=k['mac_busy_cycles_all_banks'],
             fau_units_per_bank=c.fau['silu_units']+c.fau['mul_units'],weight_fifo_capacity_bytes=fifo,
             weight_fifo_storage_bytes=4*fifo,descriptor_bytes=tags,accumulator_bytes=16 if mem else None,
             activation_storage_bytes=4*c.buffer['activation_temp_bytes'],z_storage_bytes=4*c.buffer['z_bytes'],
             output_storage_bytes=4*k['output_buffer_budget_bytes'],reduction_buffer_bytes=k['bg_scratch_bytes'],
             explicit_register_bytes=regs,total_buffer_bytes=budget,group_buffer_budget_bytes=budget,
             total_buffer_budget_bytes_per_bank=k['total_buffer_budget_bytes_per_bank']+fifo,
             total_storage_bytes=budget+regs,extended_resource_budget=budget+regs,
             effective_weight_rate=k['weight_read_bytes']/ns,per_bank_GBs=k['weight_read_bytes']/ns/4,
             useful_weight_bytes=k['weight_read_bytes'],per_bank_completion_time=','.join(map(str,done)),
             slowest_bank_delay=max(done)-min(done),bank_synchronization_wait_cycles=sum(4*max(ts)-sum(ts) for ts in skews)+k.get('barrier',0),
             communication_stall_cycles=comm,output_tail=wall-max(done),
             gather_tail=max(0,k['full_z_ready']-k['last_z_ready']),gate_up_gap_min=min(gap),
             gate_up_gap_mean=float(np.mean(gap)),gate_up_gap_max=max(gap),pim_command_count=0)
    if mem:
        assert k['mac_busy_cycles']==k['mac_busy_cycles_all_banks']
        assert k['accepted']==294912 and k['macs']==4718592
        if kind=='ramulator':
            assert k['row_hit_count']+k['row_miss_count']+k['row_conflict_count']==k['returned']
        for key in ['balanced','strict','relaxed','latency_change_pct','effective_macs_per_cycle','weight_bandwidth_stall_cycles']:
            m.pop(key,None)
        m.update(row_hit_rate=k['row_hit_count']/k['accepted'],transferred_weight_bytes=k['returned']*32,
                 request_queue_wait_cycles=k['queue_wait_ps']/769,input_chunk_peak=k['chunk'],
                 weight_arrival_interval_ns=k['gap_ps']/max(1,k['pairs'])/1000,
                 weight_supply_stall_fraction=k['weight_supply_stall_cycles']/(4*wall),
                 mac_wait_cycles=k['mac_wait_cycles']+k['barrier']+k['weight_supply_stall_cycles'],
                 z_port_active_bank_cycles=k['down_port_busy_cycles']+len({(e['bank_id'],e['start_cycle']) for e in s.zports.trace}),
                 allocated_weight_bytes=mem.mapping.allocated,padding_bytes=mem.mapping.allocated-mem.mapping.useful,
                 storage_efficiency=mem.mapping.useful/mem.mapping.allocated,
                 command_issue_interval=(k['last_issue_ps']-k['first_issue_ps'])/(769*(k['issued']-1)),
                 dram_execution_cycles=(k['last_physical_return_ps']+768)//769)
    if detail:
        save(folder/'mac_event_trace.csv',r.events)
        save(folder/'buffer_trace.csv',r.buffers)
        save(folder/'communication_trace.csv',r.communication)
        dump(folder/'metrics.json',m)
    (D/'cases').mkdir(exist_ok=True)
    (D/'cases'/(name+'.yaml')).write_text(yaml.safe_dump(cfg))
    dump(D/'cases'/(name+'.json'),m)
    print(name,wall,round(m['effective_weight_rate'],5),m['total_storage_bytes'],flush=True)
    return m

def verify(D,name):
    p=D/'traces'/name
    issued={};opened={};previous={};acts=[];pre={};last={};last_rd=-100
    blocked=0;reads=0;ref=0
    with open(p/'dram_command_trace.csv') as f:
        for r in csv.DictReader(f):
            t,b,a,j=map(int,(r['dram_cycle'],r['bank_id'],r['row'],r['request_id']))
            op=r['command']
            assert t>=blocked
            if op=='ACT':
                assert b not in opened and t>=pre.get(b,-100)+19 and t>=previous.get(b,-100)+63
                if acts:assert t>=acts[-1]+4
                if len(acts)>=4:assert t>=acts[-4]+39
                acts.append(t);previous[b]=t;opened[b]=a
            elif op=='PRE':
                assert b in opened and t>=previous[b]+45 and t>=last.get(b,-100)+8
                del opened[b];pre[b]=t
            elif op=='REFab':
                assert not opened and t>=max(pre.values(),default=-100)+19
                ref+=1
                if ref%2==0:blocked=t+456
            else:
                assert op=='RD' and opened[b]==a and t>=previous[b]+19 and t>=last_rd+4
                last[b]=last_rd=t
                assert j not in issued
                issued[j]=(t*769,b,(b<<24)+(a<<10)+32*int(r['column']))
                reads+=1
    assert reads==294912 and ref%2==0
    addrs=set()
    with open(p/'weight_request_trace.csv') as f:
        for j,r in enumerate(csv.DictReader(f),1):
            t,b,a=issued[j]
            assert j==int(r['request_id']) and int(r['physical_address'])==a and a not in addrs
            assert int(r['bank_id'])==b and int(r['earliest_issue_ps'])<=int(r['accepted_ps'])<t
            addrs.add(a)
    assert len(addrs)==reads
    with open(p/'weight_completion_trace.csv') as f:
        for r in csv.DictReader(f):
            t,b,_=issued.pop(int(r['request_id']))
            end=t+21*769
            assert (t,b,end,(end+999)//1000)==tuple(int(r[k]) for k in ('command_issue_ps','bank_id','completion_ps','fifo_pu_cycle'))
    assert not issued
    # Check every MAC beat against the corresponding request and completion.
    expected=np.zeros((reads+1,5),dtype=np.int64)
    with open(p/'weight_request_trace.csv') as f:
        for r in csv.DictReader(f):
            expected[int(r['request_id']),:4]=(int(r['bank_id']),int(r['global_row']),int(r['column_start']),['Gate','Up','Down'].index(r['matrix_type']))
    with open(p/'weight_completion_trace.csv') as f:
        for r in csv.DictReader(f):expected[int(r['request_id']),4]=int(r['fifo_pu_cycle'])
    count=np.zeros(reads+1,dtype=np.int64)
    with open(p/'mac_beat_trace.csv') as f:
        next(f)
        for t,b,j,c,num,op,row in csv.reader(f):
            j=int(j)
            assert (int(b),int(row),int(c)-count[j],['Gate','Up','Down'].index(op))==tuple(expected[j,:4])
            assert int(t)>=expected[j,4] and int(num)>0
            count[j]+=int(num)
    assert np.all(count[1:]==16)
    print('PASS independent DRAM audit',name,reads,ref)
def validate(D):
    records=[]
    for name,kw in [('fixed_zero',dict(backend='fixed')),('default',{})]:
        cfg=config(**kw)
        if kw:cfg['memory'].update(latency=0,ports=4)
        r=execute((D,name,cfg,not kw))
        if kw:assert r['total_cycles']==18517
        else:verify(D,name)
        records.append(r)
    save(D/'backend_validation.csv',records)
if __name__=='__main__':
    D=Path(sys.argv[1])
    if len(sys.argv)>2:execute((D,'replay',yaml.safe_load(Path(sys.argv[2]).read_text()),True))
    else:validate(D)
