set -euo pipefail
export PYTHONPATH="$PWD:$S/simulator:$C" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$C/audit.py"
python "$C/gpu_benchmark_scripts/benchmark.py" "$V3/capture"
cp "$V3/capture/"* "$H/"
python "$C/communication.py"
python "$C/workspace.py"
bash "$C/backend.sh" >"$H/logs/backend.log" 2>&1
python "$C/accounting.py"
