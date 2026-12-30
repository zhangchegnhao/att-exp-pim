#!/usr/bin/env bash
set -euo pipefail
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
if ! test -f "$here/artifact_checksums.sha256"; then here=/home/ubuntu22/att-exp/sys-exp/experiments/SYS-EXP-00C/run03; fi
(cd "$here"; sha256sum --quiet -c artifact_checksums.sha256)
if test "${1:-}" = --verify; then echo "run03 delivery hashes PASS"; exit 0; fi
cd /home/ubuntu22/att-exp/moe-pim-research
export S=$(realpath ../sys-exp) G=$(realpath ../sys-exp-gpu/a100-20261229T050532Z/export)
export U=$S/experiments/SYS-EXP-00/audit-01 B0=$S/experiments/SYS-EXP-00B-0/run01 P=$S/experiments/SYS-EXP-00B-1A/run01 Z=$S/experiments/SYS-EXP-00B-1B/run01 O=$S/experiments/SYS-EXP-00B-2/run01 H=$S/experiments/SYS-EXP-00B-3/run01 J=$S/static_placement C=$S/calibration F=$S/final_integration R=$S/experiments/SYS-EXP-00B-FINAL/run01 W=$S/experiments/SYS-EXP-00B-FINAL/work
export PATH="$PWD/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export D=$W/SYS-EXP-GPU-A100 RP=/home/ubuntu22/gem5/.venvs/router-trace/bin/python
export PYTHONPATH=$F:$PWD:$S:$J:$C:$S/simulator:$S/die_model:$S/hbm_domain:$S/cosimulation
export SYS00_OUT=$R V3=$W ARROW_SITE=/home/ubuntu22/gem5/.venvs/router-trace/lib/python3.10/site-packages
export MPLCONFIGDIR=$W/mpl MPLBACKEND=Agg
export I=$S/runtime_00c Q=$S/experiments/SYS-EXP-00C/run01 TMP=$S/experiments/SYS-EXP-00C/work
export PYTHONPATH=$I:$PYTHONPATH MPLCONFIGDIR=$TMP/mpl
export FINAL=$R SRCGPU=$D HOME_C=$TMP
export A1=$Q OLD_I=$I OLD_TMP=$TMP
export N=$S/runtime_00c_run02 V=$S/experiments/SYS-EXP-00C/run02 T2=$S/experiments/SYS-EXP-00C/work02
export PYTHONPATH=$N:$PYTHONPATH MPLCONFIGDIR=$T2/mpl
export Q=$V TMP=$T2
export X3="$here/source" A2=$V
export Q=$(mktemp -d "$S/experiments/SYS-EXP-00C/replay03-XXXXXXXX")
export TMP="$Q-work"
export PYTHONPATH=$X3:$PYTHONPATH MPLCONFIGDIR=$TMP/mpl
mkdir -p "$TMP"
echo "$Q"
bash "$X3/guard.sh" before
bash "$X3/suite.sh"
bash "$X3/native.sh" matched.py
python "$X3/ports3.py"
python "$X3/ledger3.py"
python "$X3/prep.py"
python "$Q/targeted_gpu_calibration_scripts/micro.py" >"$TMP/cpu.log"
python "$Q/targeted_gpu_calibration_scripts/micro.py" --set holdout >"$TMP/hold.log"
python "$Q/targeted_gpu_calibration_scripts/reference.py" --manifest "$SRCGPU/evaluation_manifest.jsonl" >"$TMP/refcheck.log"
bash "$X3/guard.sh" after
python - "$here" <<'PY'
from verify3 import *
protect()
published=Path(sys.argv[1])
save('gpu_package_checks.json',dict(targets=read(TMP/'cpu.log'),holdout=read(TMP/'hold.log'),reference=read(TMP/'refcheck.log'),CUDA='NOT_RUN'))
z=read(published/'deterministic_reproduction.json')
for k,h in z['sha256'].items():assert digest(Q/k)==h,k
for k in ['port_regression.json','gpu_package_checks.json','independent_ledger_validation.json']:assert digest(Q/k)==digest(published/k)
save('deterministic_reproduction.json',z)
check()
print('Verified additional replay against',z['files'],'published deterministic outputs')
PY
python "$X3/report3.py"
bash "$X3/pack.sh"
