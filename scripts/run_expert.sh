#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLCONFIGDIR="$PWD/.venv/mpl-cache" MPLBACKEND=Agg PYTHONHASHSEED=0
PY=.venv/bin/python
D=results/expert_microbench/$(date -u +%Y%m%dT%H%M%S%NZ)
mkdir -p results/expert_microbench
mkdir "$D"
echo "$D"
cp configs/expert_pu.yaml "$D/"
sha256sum expert_sim/*.py experiments/*.py tests/test_expert*.py functional/expert_validation.py scripts/run_expert.sh configs/expert_pu.yaml > "$D/sources.sha256"
"$PY" -m unittest discover -s tests -v 2>&1 | tee "$D/unittest.log"
"$PY" functional/expert_validation.py > "$D/numerical.json"
"$PY" -c 'import json,sys,math; d=json.load(open(sys.argv[1])); assert all(x["allclose"] and math.isfinite(x["relative_error"]) for m in d["layouts"].values() for x in m.values())' "$D/numerical.json"
for task in single_expert ablation sensitivity; do
  "$PY" "experiments/run_$task.py" --output "$D/$task" 2>&1 | tee "$D/$task.log"
done
"$PY" experiments/plot_results.py "$D" | tee "$D/plots.log"
"$PY" experiments/check_results.py "$D" | tee "$D/checks.log"
sha256sum -c "$D/sources.sha256" > "$D/integrity.log"
echo "$D"
