from .v3_common import *
from expert_sim.memory.local_streaming_backend import *
from expert_sim.memory.address_mapping import Mapping
from expert_sim import ExpertSimulator,ExpertConfig
from collections import defaultdict
from multiprocessing import Pool
from math import ceil
import sys

V3=BASE/PARAM['baseline']
def make_config(p,n=4):
    c=ExpertConfig(**yaml.safe_load(V3.read_text())['expert'])
    c.model.update(hidden_size=p['hidden'],intermediate_size=p['intermediate'])
    c.architecture['banks_per_expert']=n
    if n==1:c.architecture["static_ecg"]=1
    c.mapping.update(layout=p['layout'] if n>1 else 'B')
    c.mac['lanes']=p['lanes']
    c.fau.update(silu_initiation_interval=p['ii'],mul_initiation_interval=p['ii'])
    c.memory['effective_weight_bandwidth_bytes_per_cycle']=p['private']
    c.interconnect['bandwidth_bytes_per_cycle']=p['intra']
    c.buffer.update(z_bytes=2*p['intermediate']//(n if c.mapping['layout']=='A' else 1),input_bytes=2*p['hidden'])
    c.input.update(organization=p['input'][:2],broadcast_bandwidth_bytes_per_cycle=p['net'],barrier=p['input']=='I2-Sync',shared_capacity_bytes=p['hidden']*2)
    c.zport.update(bytes_per_read_port_per_cycle=p['z'],bytes_per_write_port_per_cycle=p['z'])
    c.simulation['input_preloaded']=p['preloaded']
    return c
class Local(Channel):
    def bind(self,s):
        self.sim=s;self.live={}
        self.mapping=Mapping('B',0,s.h,s.i,s.tile_len[0])
        s.input.width=self.p['private']
        self.opts={'slots':self.p['fifo']//32,'outstanding':self.p['fifo']//self.p['gran']}
    def block(self,*args):pass
def compute(job):
    D,name,p,trace=job
    path=D/'traces'/name if trace else None
    m=Local(p,list(range(4)),9437184//p['gran'],path)
    try:r=ExpertSimulator(make_config(p),memory=m,experiment_id=name).run()
    finally:m.close()
    k=r.metrics
    assert k['accepted']*p['gran']==9437184 and k['macs']==4718592
    if trace:
        save(path/'mac_event_trace.csv',r.events);save(path/'buffer_trace.csv',r.buffers);save(path/'intra_bg_communication_trace.csv',r.communication)
    keys='total_cycles mac_arithmetic_utilization weight_supply_stall_cycles input_supply_stall_cycles z_operand_stall_cycles buffer_stall_cycles shared_input_storage_bytes private_input_storage_bytes local_chunk_storage_bytes input_operand_consumed_bytes input_network_payload_bytes input_broadcast_merge_ratio input_network_busy_cycles input_wait_cycles input_barrier_wait_cycles fau_wait_element_cycles activation_stall_cycles z_port_conflict_cycles total_storage_bytes'.split()+KEYS+EXTRA
    wall=k['total_cycles']
    res=dict(case=name,**p,**{key:k[key] for key in keys})
    res.update(weight_supply_model=p['model'],local_bandwidth=p['rate'],max_active_streaming_banks=p['active'],mac_lanes=p['lanes'],weight_fifo_bytes=p['fifo'],elapsed_time_ns=wall,
       effective_weight_bandwidth=9437184/wall,fifo_peak_bytes=k['weight_fifo_peak_bytes'],bank_synchronization_wait_cycles=k['barrier'],input_operand_consumption_bytes=k['input_operand_consumed_bytes'],
       extended_storage=k['total_storage_bytes']+4*(p['fifo']+8*p['fifo']//p['gran']+4),input_network_utilization=k['input_network_busy_cycles']/wall)
    print(name,wall,flush=True)
    return res
def run(D):
    assert (D/'local_streaming_microbenchmarks.csv').exists()
    cases={}
    def add(name,**args):
        cases[name]=settings(**args)
    for l in (8,16):
        add('B'+str(l),model='M0',fifo=128,lanes=l,z=2*l,private=2*l,input='I2-Free',net=2*l)
    for l in (1,2,4,8,16,32,64):
        add('M0_'+str(l),model='M0',fifo=128,lanes=l)
        add('M0match_'+str(l),model='M0',fifo=128,lanes=l,z=l*2,private=l*2)
        for rate in (4,8,16,32,64,128):
            add(f'M1_{rate}_{l}',lanes=l,rate=rate)
            if l in (rate//4,rate//2,rate):
                add(f'match_{rate}_{l}',lanes=l,rate=rate,z=2*l,private=2*l)
    for rate in (8,32,128):
        for a in [1,2,4]:
            for l in sorted({1,2,4,8,16,32,64}):
                add(f'M2_{rate}_{a}_{l}',model='M2',lanes=l,rate=rate,active=a)
        for f in [64,128,256,512,1024]:
            add(f'fifo_{rate}_{f}',lanes=rate//2,rate=rate,fifo=f)
        for g in [16,32,64]:
            for delay in [0,4,16]:
                add(f'iface_{rate}_{g}_{delay}',lanes=rate//2,rate=rate,gran=g,startup=delay)
        for model,a in [('M1',4),('M2',2)]:
            for mode in ('I0','I2-Free','I2-Sync','I3'):
                for net in ([128] if mode=='I0' else [16,32,64,128,256,512]):
                    add(f'input_{model}_{rate}_{mode}_{net}',model=model,active=a,input=mode,net=net,rate=rate,lanes=rate//2)
    for ii in [4,32,64]:
        for z in [16,32,128]:
            add(f'high_{ii}_{z}',rate=128,lanes=64,ii=ii,z=z)
    with Pool(8,maxtasksperchild=5) as pool:
        rows=pool.map(compute,[(D,n,p,n in ('M1_32_16','M2_128_2_64')) for n,p in cases.items()],chunksize=1)
    assert [r['total_cycles'] for r in rows[:2]]==[1009009,1008596]
    save(D/'weight_supply_comparison.csv',rows)
    for filename,prefix in [('input_robustness','input'),('fifo_sensitivity','fifo'),('interface_sensitivity','iface'),('parallelism_limit_results','M2'),('operand_sensitivity','high')]:
        save(D/(filename+'.csv'),[r for r in rows if r['case'].startswith(prefix)])
    groups=defaultdict(list)
    for r in rows:
        family=r['case'].split('_')[0]
        if family in ('M0','M0match','M1','match','M2'):
            groups[family,r['rate'],r['active']].append(r)
    choices=[]
    for (family,rate,a),rr in groups.items():
        best=min(v['total_cycles'] for v in rr)
        for r in rr:r['relative_performance']=best/r['total_cycles']
        s=dict(family=family,model=rr[0]['model'],rate=rate,active=a,best_cycles=best,ideal_lane=rate/2,tested_lanes=[r['lanes'] for r in rr])
        for pct in [90,95,99]:
            s['L'+str(pct)]=min(r['lanes'] for r in rr if r['total_cycles']*pct<=best*100)
        choices.append(s)
    save(D/'bandwidth_lane_matching.csv',[r for rr in groups.values() for r in rr])
    save(D/'mac_lane_selection.csv',choices)
    dump(D/'summary.json',dict(status='PASS',records=len(rows),selection=choices))
    print('PASS',len(rows),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
