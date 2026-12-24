#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR="$PWD/.venv/mpl-cache" MPLBACKEND=Agg
P=.venv/bin/python
D=${1:?Supply a completed V3.1 run directory}
grep -q 'PASS' "$D/summary.json"
E=results/expert_v4_phase_a/$(basename "$D")
mkdir -p results/expert_v4_phase_a
mkdir "$E"
exec > >(tee "$E/run.log") 2>&1
set -x
"$P" -m experiments.run_ecg validate "$E" |tee "$E/validate.log"
"$P" -m unittest tests.test_v31_ecg.Groups -v 2>&1 | tee "$E/new_tests.log" | tail -6
"$P" -m experiments.run_ecg sweep "$E" |tee "$E/sweep.log"
"$P" -m experiments.run_ecg concurrent "$E" |tee "$E/concurrency.log"
"$P" -m unittest discover -s tests -v 2>&1 |tee "$E/unittest.log" | tail -6
"$P" -m experiments.finish_ecg choose "$D" "$E" |tee "$E/checks.log"
"$P" -m experiments.plot_v31_ecg_results "$D" "$E"
echo "PASS $E"
