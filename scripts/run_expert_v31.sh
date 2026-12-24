#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR="$PWD/.venv/mpl-cache" MPLBACKEND=Agg
P=.venv/bin/python
D=results/expert_v31/$(date -u +%Y%m%dT%H%M%S%NZ)
mkdir -p results/expert_v31
mkdir "$D"
echo "$D"
exec > >(tee "$D/run.log") 2>&1
set -x
"$P" -m unittest tests.test_expert_pipeline tests.test_expert_validation tests.test_expert_v2 tests.test_v3_dram tests.test_v3_fixed -v 2>&1 | tee "$D/regression.log" | tail -5
"$P" -m experiments.finish_ecg regress "$D" "$D"
"$P" -m experiments.run_dram_characterization "$D" | tee "$D/native.log"
bash ramulator_bridge/build_ecg.sh > "$D/build.log" 2>&1
"$P" -m experiments.run_v31_microbenchmarks "$D" | tee "$D/micro.log"
"$P" -m unittest tests.test_v31_ecg.Streams -v 2>&1 |tee "$D/local_tests.log" | tail -6
"$P" -m experiments.run_v31_bandwidth "$D" |tee "$D/bandwidth.log"
"$P" -m experiments.finish_ecg snapshot "$D" "$D"
"$P" -m unittest discover -s tests -v 2>&1 |tee "$D/unittest.log" | tail -6
echo "PASS $D"
