import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from expert_sim import ExpertSimulator, load_config
from experiments.common import output_dir, result_summary, traces, write_csv, write_json


def cases(cfg=None):
    cfg = cfg or load_config(ROOT/"configs/expert_pu.yaml")
    full = 2*cfg.model["intermediate_size"]*cfg.model["activation_bytes"]//cfg.architecture["banks_per_expert"]
    rows = []
    for j,label in enumerate(["serial","async_fau","tile_fusion","incremental_gather","ping_pong","layout_A","layout_B"]):
        ov = {"mapping.layout":"A" if j==5 else "B", "pipeline.asynchronous_fau":j>=1,
              "pipeline.tile_fusion":j>=2, "pipeline.incremental_all_gather":j>=3,
              "interconnect.all_gather_group_tiles":1, "pipeline.output_ping_pong":j>=4}
        if j<2:
            ov["buffer.activation_temp_bytes"]=full
        if j==5:
            ov["buffer.z_bytes"]=full//2
        rows.append((f"E{min(5,j)}_{label}",ov))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/expert_pu.yaml")
    parser.add_argument("--output")
    args=parser.parse_args()
    cfg=load_config(ROOT/args.config)
    out=output_dir("ablation",args.output)
    results=[]
    for name,overrides in cases(cfg):
        result=ExpertSimulator(cfg,experiment_id=name,overrides=overrides).run()
        results.append(result)
        print(name,result.metrics["total_cycles"])
    for r in results:
        for ref in results[:2]:
            r.metrics["speedup_vs_"+ref.experiment_id[:2]]=ref.metrics["total_cycles"]/r.metrics["total_cycles"]
    write_csv(out/"ablation_results.csv",({"experiment_id":r.experiment_id,**r.metrics} for r in results))
    write_json(out/"summary.json",[result_summary(r) for r in results])
    traces(results,out)
    print(out)


if __name__=="__main__":
    main()
