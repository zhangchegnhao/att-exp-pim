#!/usr/bin/env bash
set -euo pipefail
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
if test -f "$here/artifact_checksums.sha256"; then
 (cd "$here";sha256sum --quiet -c artifact_checksums.sha256)
 if test "${1:-}" = --verify;then echo "SYS-EXP-00C run02 | checksums PASS";exit 0;fi
 export N="$here/source"
else
 export N="$here"
fi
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
export PYTHONPATH=$N:$PYTHONPATH
export V=$(mktemp -d "$S/experiments/SYS-EXP-00C/replay02-XXXXXXXX")
export Q="$V" TMP="$V-work" MPLCONFIGDIR="$V-work/mpl"
mkdir "$TMP" "$Q/logs"
echo "$Q"
bash "$N/guard.sh" before >"$Q/logs/protect_before" 2>&1
bash "$N/test_suite.sh" --long
Q="$TMP/repeat" TMP="$TMP/independent" bash "$N/test_suite.sh"
python "$N/regress02.py"
bash "$N/guard.sh" after >"$Q/logs/protect_after" 2>&1
bash "$N/package.sh"
if test -f "$here/deterministic_reproduction.json";then
 python - "$here" <<'PY'
from common02 import *
ref=Path(sys.argv[1])
assert j('deterministic_reproduction')['sha256']==read(ref/'deterministic_reproduction.json')['sha256']
assert sha(Q/'long_local_exp.csv')==sha(ref/'long_local_exp.csv')
print('Published deterministic results and 2226-row native execution match')
PY
fi
