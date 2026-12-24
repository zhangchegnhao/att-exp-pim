from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from expert_sim import ExpertSimulator, load_config
from experiments.common import result_summary, output_dir, write_csv, write_json, traces


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/expert_pu.yaml")
    parser.add_argument("--output")
    args=parser.parse_args()
    cfg=load_config(ROOT/args.config)
    out=output_dir("sensitivity",args.output)
    local_z=cfg.model["intermediate_size"]*cfg.model["activation_bytes"]//cfg.architecture["banks_per_expert"]
    campaigns={"mac_bandwidth_sensitivity":[],"fau_sensitivity":[],"tile_size_sensitivity":[],
               "communication_sensitivity":[],"all_gather_granularity":[],"bank_skew_sensitivity":[],"buffer_pressure":[]}

    summaries=[]
    stress=[]
    def sweep(target,rows):
        for label,overrides,parameters in rows:
            r=ExpertSimulator(cfg,experiment_id=label,overrides=overrides).run()
            summaries.append(result_summary(r))
            if target is campaigns["buffer_pressure"] or target is campaigns["bank_skew_sensitivity"]:
                stress.append(r)
            row={"experiment_id":label,**parameters,**r.metrics}
            target.append(row)

    sweep(campaigns["mac_bandwidth_sensitivity"],[(f"mac{lanes}_bw{bw}",{"mac.lanes":lanes,"memory.effective_weight_bandwidth_bytes_per_cycle":bw},{"mac_lanes":lanes,"weight_bandwidth_B_per_cycle":bw}) for lanes in (8,16,32,64,128) for bw in (16,32,64,128)])
    sweep(campaigns["fau_sensitivity"],[(f"silu_lat{lat}_ii{ii}",{"fau.silu_latency_cycles":lat,"fau.silu_initiation_interval":ii},{"silu_latency_cycles":lat,"silu_initiation_interval":ii}) for lat in (4,12,32,64) for ii in (1,4,8,16,32,64)])
    sweep(campaigns["tile_size_sensitivity"],[(f"tile{tile}",{"mapping.gate_up_tile_size":tile,"buffer.activation_temp_bytes":2*tile*cfg.model["activation_bytes"]},{"tile_size":tile}) for tile in (4,8,16,32,64,192)])
    sweep(campaigns["communication_sensitivity"],[(f"bg_bw{bw}",{"interconnect.bandwidth_bytes_per_cycle":bw},{"bandwidth_B_per_cycle":bw}) for bw in (4,8,16,32,64)])
    sweep(campaigns["all_gather_granularity"],[(f"gather_group{group}",{"interconnect.all_gather_group_tiles":group},{"tiles_per_all_gather":group}) for group in (1,2,3,4,6,12)])
    skews=(0,[0,8,16,24],[0,8,32,64],[0,16,32,64])
    sweep(campaigns["bank_skew_sensitivity"],[("skew_"+"_".join(map(str,s if isinstance(s,list) else [s])),{"simulation.bank_start_skew_cycles":s},{"bank_start_skew_cycles":str(s)}) for s in skews])
    sweep(campaigns["buffer_pressure"],[("activation32",{"buffer.activation_temp_bytes":32},{"activation_temp_bytes":32}),
                                          ("single_output_buffer",{"pipeline.output_ping_pong":False},{"output_ping_pong":False}),
                                          ("shared_mac_bus",{"simulation.independent_compute_communication":False},{"independent_compute_communication":False})])
    sweep(campaigns["buffer_pressure"],[
        ("slow64",{"fau.silu_latency_cycles":64,"fau.silu_initiation_interval":64},{}),
        ("slow32",{"buffer.activation_temp_bytes":32,"fau.silu_latency_cycles":64,"fau.silu_initiation_interval":64},{}),
        ("stress96",{"buffer.activation_temp_bytes":32,"fau.silu_latency_cycles":64,"fau.silu_initiation_interval":96},{}),
        ("input_external",{"simulation.input_preloaded":False},{}),
        ("serial_skew",{"pipeline.asynchronous_fau":False,"simulation.bank_start_skew_cycles":[0,8,32,64]},{}),
        ("serial_tiles",{"pipeline.asynchronous_fau":False},{}),
        ("slow_link",{"interconnect.bandwidth_bytes_per_cycle":1},{}),
        ("skew_shared",{"simulation.independent_compute_communication":False,"simulation.bank_start_skew_cycles":[0,8,32,64]},{}),
        ("A_slow_reducer",{"mapping.layout":"A","buffer.z_bytes":local_z,"reduction.adders":1},{}),
        ("A_bw4",{"mapping.layout":"A","buffer.z_bytes":local_z,"interconnect.bandwidth_bytes_per_cycle":4},{}),
        ("A_bw16",{"mapping.layout":"A","buffer.z_bytes":local_z},{}),
        ("B_output32",{"mapping.down_output_tile_size":32},{})])
    for name,rows in campaigns.items():
        write_csv(out/f"{name}.csv",rows)
    traces(stress,out)
    write_json(out/"summary.json",summaries)
    print(out)
    for name,rows in campaigns.items():
        if rows:
            lo=min(rows,key=lambda r:r["total_cycles"])
            hi=max(rows,key=lambda r:r["total_cycles"])
            print(name,"runs",len(rows),"best",lo["total_cycles"],lo["experiment_id"],"slowest",hi["total_cycles"],hi["experiment_id"])


if __name__=="__main__":
    main()
