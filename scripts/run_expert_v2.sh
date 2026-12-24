#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLCONFIGDIR="$PWD/.venv/mpl-cache" MPLBACKEND=Agg PYTHONHASHSEED=0
D=results/expert_v2/$(date -u +%Y%m%dT%H%M%S%NZ)
mkdir -p results/expert_v2
mkdir "$D"
echo "$D"
P=.venv/bin/python
cp configs/expert_pu_v2.yaml "$D/config_snapshot.yaml"
sha256sum expert_sim/*.py experiments/*.py tests/*.py configs/*.yaml functional/*.py scripts/run_expert_v2.sh archives/expert_v1_20261215.tar.gz > "$D/sources.sha256"
"$P" -m unittest tests.test_expert_pipeline tests.test_expert_validation -v 2>&1 | tee "$D/v1_unittest.log"
"$P" -m unittest discover -s tests -v 2>&1 | tee "$D/unittest.log"
"$P" experiments/run_v2.py "$D" 2>&1 | tee "$D/run.log"
"$P" experiments/plot_v2_results.py "$D" 2>&1 | tee "$D/plots.log"
"$P" experiments/check_v2.py "$D" 2>&1 | tee "$D/checks.log"
sha256sum -c "$D/sources.sha256" > "$D/integrity.log"
echo "$D"
