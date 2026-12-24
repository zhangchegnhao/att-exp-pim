#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR="$PWD/.venv/mpl-cache" MPLBACKEND=Agg
P=.venv/bin/python
D=results/expert_v3/$(date -u +%Y%m%dT%H%M%S%NZ)
mkdir -p results/expert_v3
mkdir "$D"
echo "$D"
exec > >(tee "$D/run.log") 2>&1
trap 'echo "FAIL line $LINENO $BASH_COMMAND" > "$D/FAILED"' ERR
set -x
bash scripts/v3_regress.sh "$D"
"$P" -m experiments.check_v3 snapshot "$D"
bash ramulator_bridge/build.sh > "$D/build.log" 2>&1
"$P" -m experiments.run_dram_characterization "$D" | tee "$D/native.log"
"$P" -m experiments.run_weight_mapping "$D" | tee "$D/mapping.log"
"$P" -m unittest tests.test_v3_fixed -v 2>&1 | tee "$D/fixed.log"
"$P" -m unittest tests.test_v3_dram.Joint.test_single_bank_gemv -v
"$P" -m unittest tests.test_v3_dram tests.test_v3_fixed -v 2>&1 | tee "$D/integration.log"
"$P" -m experiments.run_dram_expert "$D" | tee "$D/joint.log"
"$P" -m experiments.run_v3_sensitivity "$D" | tee "$D/sweep.log"
"$P" -m unittest discover -s tests -v 2>&1 | tee "$D/unittest.log" | tail -6
"$P" -m experiments.plot_v3_results "$D"
"$P" -m experiments.check_v3 check "$D" | tee "$D/checks.log"
echo "PASS $D"
