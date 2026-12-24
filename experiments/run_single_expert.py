from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from expert_sim import ExpertSimulator, load_config
from experiments.common import output_dir, result_summary, traces, write_json


def main():
    parser = argparse.ArgumentParser(description="Run the default cycle-level Expert PU case")
    parser.add_argument("--config", default="configs/expert_pu.yaml")
    parser.add_argument("--output")
    parser.add_argument("--layout",choices=["A","B"])
    args = parser.parse_args()
    cfg = load_config(ROOT/args.config)
    if args.layout:
        cfg.mapping["layout"] = args.layout
    out = output_dir("single_expert", args.output)
    result = ExpertSimulator(cfg, experiment_id=out.name).run()
    write_json(out/"summary.json", result_summary(result))
    traces([result], out)
    print(out)
    print(result.metrics)


if __name__ == "__main__":
    main()
