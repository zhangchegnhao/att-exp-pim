#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg WORKERS="${WORKERS:-12}"
export MPLCONFIGDIR="$PWD/.venv/mpl-cache" PYTHONPATH="$PWD" PATH="$PWD/.venv/bin:$PATH"
D="results/expert_v4_phase_b/$(date -u +%Y%m%dT%H%M%S%NZ)"
mkdir -p results/expert_v4_phase_b
mkdir "$D" "$D/baseline"
echo "$D"
exec > >(tee "$D/run.log") 2>&1
set -x
python -m unittest -v $(find tests -name 'test_*.py' ! -name 'test_expert_die_phase_b.py' | sort) >"$D/baseline/unittest.log" 2>&1
grep 'Ran 132 tests' "$D/baseline/unittest.log"
python -m experiments.finish_phase_b baseline "$D" | tee "$D/baseline/replay.log"
bash ramulator_bridge/build_die.sh >"$D/build.log" 2>&1
python -m unittest tests.test_expert_die_phase_b -v >"$D/new_tests.log" 2>&1
for stage in pilot validate sweep; do
    python -m experiments.run_phase_b "$stage" "$D" | tee "$D/$stage.log"
done
python -m unittest discover -s tests -v >"$D/unittest.log" 2>&1
python -m experiments.finish_phase_b collect "$D" | tee "$D/checks.log"
python -m experiments.plot_phase_b "$D"
python -m experiments.finish_phase_b archive "$D"
python -m experiments.report_phase_b "$D"
