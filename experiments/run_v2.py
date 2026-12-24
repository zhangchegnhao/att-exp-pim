"""Staged sweeps over the original ExpertSimulator. Run from the repository root."""
import argparse
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from dataclasses import asdict
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from expert_sim import ExpertSimulator, load_config
from expert_sim.simulator import Deadlock
from experiments.common import write_csv, write_json, traces

def fau(sl=64,si=32,ml=4,mi=32):
    return dict(zip(("fau.silu_latency_cycles","fau.silu_initiation_interval",
                     "fau.mul_latency_cycles","fau.mul_initiation_interval"),(sl,si,ml,mi)))

def out(size=32,n=2):
    return {"mapping.down_output_tile_size":size,"buffer.output_buffer_count":n,
            "pipeline.output_ping_pong":n>1,"buffer.output_buffer_bytes_each":4*size}

LOW=fau()
SMALL=LOW|{"buffer.activation_temp_bytes":32}
BASE=SMALL|out()

def early(stage):
    if stage==1:
        for l,i in product((12,32,64),(4,16,32,64)):
            yield "fau_sensitivity",f"S_{l}_{i}",fau(l,i,4,1)
        for l,i in product((4,8,16,32),(1,4,8,16,32,64)):
            yield "fau_sensitivity",f"M_{l}_{i}",fau(12,4,l,i)
        for sl,si,ml,mi in [(64,32,4,16),(64,32,4,32),(64,32,8,32),(64,32,16,32),
                            (64,32,32,32),(64,32,4,64),(32,64,4,32),(64,64,32,64)]:
            yield "fau_sensitivity",f"J_{sl}_{si}_{ml}_{mi}",fau(sl,si,ml,mi)
    if stage==2:
        for t,b in product((4,8,16,32),(16,24,32,48,64,128)):
            yield "activation_buffer_sensitivity",f"T{t}_B{b}",LOW|{"mapping.gate_up_tile_size":t,"buffer.activation_temp_bytes":b}
        for t,n,b in product((16,32,64,128),(1,2),(4,8,16,32)):
            yield "output_buffer_sensitivity",f"O{t}_{n}_{b}",SMALL|out(t,n)|{"interconnect.bandwidth_bytes_per_cycle":b}

def simulate(job):
    group,key,overrides=job
    cfg=load_config(ROOT/'configs/expert_pu_v2.yaml')
    flat=asdict(cfg)
    for path,value in overrides.items():
        section,k=path.split(".")
        flat[section][k]=value
    row=dict(group=group,experiment_id=key,config=flat)
    try:
        sim=ExpertSimulator(cfg,experiment_id=key,overrides=overrides)
        r=sim.run()
        assert r.config==flat
        row.update(status="PASS",metrics=r.metrics)
    except (Deadlock,ValueError) as e:
        row.update(status="DEADLOCK" if isinstance(e,Deadlock) else "INVALID",error=str(e))
    return row

def flatten(row):
    return {**{k:v for k,v in row.items() if k not in ("config","metrics")},
            **{g+"."+k:v for g,d in row['config'].items() for k,v in d.items()},**row.get('metrics',{})}

def save(root,rows):
    for group in sorted({r["group"] for r in rows}):
        part=[r for r in rows if r["group"]==group]
        write_csv(root/(group+".csv"),map(flatten,part))
        passed=[r['metrics']['total_cycles'] for r in part if r['status']=='PASS']
        print(group,len(passed),len(part),min(passed),max(passed),flush=True)
        for r in part:
            if r["status"]!="PASS" and not ((group=="activation_buffer_sensitivity" or r["experiment_id"]=="without_tile") and
                r["status"]=="DEADLOCK" and r["config"]["buffer"]["activation_temp_bytes"]<2*r["config"]["mapping"]["gate_up_tile_size"]):
                raise RuntimeError(r)

def inp(org='I2',bw=128,chunk=256,skew=0,pause=0,barrier=False,path="independent"):
    return {"input.organization":org,"input.broadcast_bandwidth_bytes_per_cycle":bw,
            "input.local_chunk_bytes":chunk,"simulation.bank_start_skew_cycles":skew,
            "input.pause_period_dots":pause,"input.barrier":barrier,"input.path":path}

def input_jobs():
    for org in ("I0","I1","I2","I3"):
        yield "input_sharing_results",org,BASE|inp(org)
    for lanes,bw in product((16,32,64),(32,64,128,256,512)):
        yield "input_bandwidth_sensitivity",f"L{lanes}_W{bw}",BASE|inp(bw=bw)|{"mac.lanes":lanes}
    for size in (128,256,512,1024):
        yield "input_prefetch",f"prefetch{size}",BASE|inp("I3",256,size,[0,16,32,64],17)
    for size in (64,128,256,512,1024):
        for stress in [0,1]:
            yield "input_chunk_sensitivity",f"C{size}_{stress}",BASE|inp("I3",128,size,[0,16,32,64] if stress else 0,17*stress)
    for org,idx in product(("I0","I1","I2","I3"),range(3)):
        skew=[[0,0,0,0],[0,8,16,24],[0,16,32,64]][idx]
        for per in (0,17):
            yield "input_skew_sensitivity",f"{org}_s{idx}_p{per}",BASE|inp(org,skew=skew,pause=per)
    for bw,barrier in product((128,256,512),(False,True)):
        yield "input_sync",f"sync{int(barrier)}_{bw}",BASE|inp("I2",bw,256,[0,16,32,64],17,barrier)
    for org in ("I2","I3"):
        yield "input_sharing_results",org+"_mux",BASE|inp(org,path="shared")

def ports(mode="Z1",bw=128,group=2):
    return {"zport.port_sharing_mode":mode,"zport.partition_count":4 if mode=="Z3" else 1,
            "zport.bytes_per_read_port_per_cycle":bw,"zport.bytes_per_write_port_per_cycle":bw,
            "interconnect.all_gather_group_tiles":group}

def z_jobs():
    for z,bw,g in product(("Z0","Z1","Z2","Z3"),(16,32,64,128),(1,2,4)):
        yield "zbuffer_port_results",f"{z}_{bw}_{g}",BASE|ports(z,bw,g)
    for z in ("Z1","Z2","Z3"):
        yield "zbuffer_pressure",z+"_stress",BASE|ports(z,16,4)|{"interconnect.bandwidth_bytes_per_cycle":64,
            "simulation.bank_start_skew_cycles":[0,8,32,1000],"mapping.gate_up_tile_size":4}

# The balanced design retains private inputs pending physical multicast validation.
START=BASE|ports("Z1",128,2)
FINAL=BASE|ports("Z1",128,4)|{"mapping.gate_up_tile_size":8,"buffer.activation_temp_bytes":16}
SYNC=inp("I2",barrier=True)

def joint():
    chain=[("V1",{}),("V2-A",LOW),("V2-B",SMALL),("V2-C",BASE),
           ("V2-D",BASE|SYNC),("V2-E",BASE|SYNC|ports("Z1",128,1)),("V2-F",FINAL)]
    for k,d in chain:
        yield "joint_ablation",k,d
    for k,d in [("FAU",fau(12,4,4,1)),("activation",{"buffer.activation_temp_bytes":64}),
                ("output",out(128)),("Z",ports("Z0",128,4)),("group",{"interconnect.all_gather_group_tiles":1}),
                ("private",SYNC),("tile",{"mapping.gate_up_tile_size":16})]:
        yield "leave_one_out","without_"+k,FINAL|d
    yield "leave_one_out","restore_tile_and_capacity",FINAL|{"mapping.gate_up_tile_size":16,"buffer.activation_temp_bytes":32}
    for org,layout,bw in product(("I0","I2"),("A","B"),(4,16)):
        for style in ("payload","slots"):
            tile=128 if layout=="A" and style=="payload" else 32
            yield "layout_comparison",f"{layout}_{org}_{bw}_{style}",FINAL|out(tile)|inp(org,barrier=org=="I2")|{
                "mapping.layout":layout,"buffer.z_bytes":384 if layout=="A" else 1536,
                "interconnect.bandwidth_bytes_per_cycle":bw}
    for org,stress in product(("private","free","sync","fifo"),(0,1)):
        yield "joint_stress",f"{org}_stress{stress}",FINAL|inp(dict(private="I0",free="I2",sync="I2",fifo="I3")[org],
             128,256,[0,16,32,64] if stress else 0,17*stress,org=="sync")
    yield "joint_stress","starter",START|inp("I3")|fau(64,32,4,16)
    for org in ("I0","I2","I3"):
        for t,o,g in [(4,16,1),(8,16,1),(8,16,2),(8,32,2),(16,16,1),(16,32,2),(16,64,2),(16,128,4),
                      (8,16,4),(4,16,4),(8,32,4),(16,32,4),(16,16,4),(16,64,4),(16,128,12)]:
            yield "design_pool",f"D_{org}_{t}_{o}_{g}",LOW|out(o)|inp(org,barrier=org=="I2")|ports("Z1",128,g)|{
                "buffer.activation_temp_bytes":2*t,"mapping.gate_up_tile_size":t}
    for j,ov in enumerate([ports("Z3",32),ports("Z2",128),ports("Z1",64),fau(32,64,4,32),
              fau(64,32,4,64),out(16,1),out(32,1),fau(64,32,16,32),fau(64,32,32,32)]):
        for org in ("I0","I2"):
            yield "design_pool",f"alt_{org}_{j}",START|inp(org,barrier=org=="I2")|ov

def trace(root,r):
    from expert_sim import ExpertConfig
    key=r["experiment_id"]
    sim=ExpertSimulator(ExpertConfig(**r["config"]),experiment_id=key,detail=True)
    res=sim.run()
    assert res.metrics==r["metrics"],key
    path=root/"traces"/key
    path.mkdir(parents=True)
    traces([res],path)
    write_json(path/"summary.json",r)
    for name,records in [('input_access',sim.input.access),('input_network',sim.input.network),
                         ('zbuffer_access',sim.zports.trace)]:
        if not records:
            (path/(name+"_trace.csv")).write_text("start_cycle,end_cycle,offset_bytes,bytes,receivers,logical_bytes\n")
        else:
            write_csv(path/(name+"_trace.csv"),(dict(experiment_id=key,**x) for x in records))

def campaign(root,stage):
    from experiments.pareto import frontier
    allrows=[]
    for i,jobs in enumerate([early(1),early(2),input_jobs(),z_jobs(),joint()],1):
        path=root/f"E{i}.json"
        if stage and stage!=i:
            if path.exists():
                allrows+=json.loads(path.read_text())
            continue
        with ProcessPoolExecutor(int(os.environ.get("V2_WORKERS","6"))) as ex:
            runs=list(ex.map(simulate,jobs))
        save(root,runs)
        write_json(path,runs)
        allrows+=runs
    if stage and stage!=5:
        return
    ids={r["experiment_id"]:r for r in allrows}
    assert len(ids)==len(allrows)
    pool=[r for r in allrows if r["group"]=="design_pool"]
    front=frontier(pool)
    write_csv(root/"pareto_candidates.csv",map(flatten,front))
    write_csv(root/"resource_summary.csv",map(flatten,allrows))
    assert any(r['config']==ids['V2-F']['config'] for r in front)
    feasible=[r for r in front if r["metrics"]["strict"]]
    fast=min(feasible,key=lambda r:(r["metrics"]["total_cycles"],r["metrics"]["input_network_bw"]))
    small=min(feasible,key=lambda r:(r["metrics"]["total_storage_bytes"],r["metrics"]["communication_busy_cycles"]))
    picks={"performance":fast["experiment_id"],"storage":small["experiment_id"],"balanced":"V2-F"}
    print("front",len(front),picks,flush=True)
    write_json(root/"summary.json",dict(candidates=picks,pareto=[r["experiment_id"] for r in front],runs=allrows))
    import yaml
    for name,k in picks.items():
        (root/(name+".yaml")).write_text(yaml.safe_dump(ids[k]["config"],sort_keys=False))
    for k in dict.fromkeys(["V1",*picks.values(),"V2-E","free_stress1","sync_stress1","fifo_stress1","A_I0_16_payload","Z1_stress"]):
        print("trace",k,flush=True)
        trace(root,ids[k])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--stage",type=int,choices=range(1,6))
    args=parser.parse_args()
    campaign(args.root,args.stage)
