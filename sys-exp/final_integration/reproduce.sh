#!/usr/bin/env bash
set -euo pipefail
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
if test -f "$here/artifact_checksums.sha256"; then
 (cd "$here";sha256sum --quiet -c artifact_checksums.sha256)
 if test "${1:-}" = --verify;then echo "Artifact checksums OK";exit 0;fi
 export F=$here/source
else
 export F=$here
fi
cd /home/ubuntu22/att-exp/moe-pim-research
export S=$(realpath ../sys-exp) G=$(realpath ../sys-exp-gpu/a100-20261229T050532Z/export)
export U=$S/experiments/SYS-EXP-00/audit-01 B0=$S/experiments/SYS-EXP-00B-0/run01 P=$S/experiments/SYS-EXP-00B-1A/run01 Z=$S/experiments/SYS-EXP-00B-1B/run01 O=$S/experiments/SYS-EXP-00B-2/run01 H=$S/experiments/SYS-EXP-00B-3/run01 J=$S/static_placement C=$S/calibration
parent=$S/experiments/SYS-EXP-00B-FINAL
export R=$(mktemp -d "$parent/replay-XXXXXXXX")
export W=$R-work
mkdir "$W" "$R/logs"
export PATH="$PWD/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export D=$W/SYS-EXP-GPU-A100 RP=/home/ubuntu22/gem5/.venvs/router-trace/bin/python
export PYTHONPATH=$F:$PWD:$S:$J:$C:$S/simulator:$S/die_model:$S/hbm_domain:$S/cosimulation
export SYS00_OUT=$R V3=$W ARROW_SITE=/home/ubuntu22/gem5/.venvs/router-trace/lib/python3.10/site-packages
export MPLCONFIGDIR=$W/mpl MPLBACKEND=Agg
echo "$R"
bash "$F/guard.sh" before
bash "$F/archive.sh"
bash "$F/regress.sh"
python "$F/profile_final.py"
bash "$F/place.sh" >"$R/logs/place"
python "$F/trace_final.py" >"$R/logs/trace"
python "$F/check_scope.py"
python "$F/gpu_final.py"
python "$F/graphs.py"
bash "$F/analysis.sh"
bash "$F/local.sh" >"$R/logs/local"
bash "$F/recheck.sh" >"$R/logs/repeat"
(
 export R=$W/second
 python "$F/gpu_final.py"
 python "$F/graphs.py"
 bash "$F/analysis.sh"
)
bash "$F/guard.sh" after
python "$F/audit_final.py"
python "$F/ready.py"
python "$F/figures_final.py"
bash "$F/package_final.sh"
echo "Verified $R"
