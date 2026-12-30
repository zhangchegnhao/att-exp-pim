#!/usr/bin/env bash
set -euo pipefail
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
if test -f "$here/artifact_checksums.sha256";then
 (cd "$here"; sha256sum --quiet -c artifact_checksums.sha256)
 if test "${1:-}" = --verify;then echo "SYS-EXP-00C checksums PASS";exit 0;fi
 export I="$here/source"
else
 export I="$here"
fi
cd /home/ubuntu22/att-exp/moe-pim-research
export S=$(realpath ../sys-exp) G=$(realpath ../sys-exp-gpu/a100-20261229T050532Z/export)
export U=$S/experiments/SYS-EXP-00/audit-01 B0=$S/experiments/SYS-EXP-00B-0/run01 P=$S/experiments/SYS-EXP-00B-1A/run01 Z=$S/experiments/SYS-EXP-00B-1B/run01 O=$S/experiments/SYS-EXP-00B-2/run01 H=$S/experiments/SYS-EXP-00B-3/run01 J=$S/static_placement C=$S/calibration F=$S/final_integration R=$S/experiments/SYS-EXP-00B-FINAL/run01 W=$S/experiments/SYS-EXP-00B-FINAL/work
export PATH="$PWD/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export D=$W/SYS-EXP-GPU-A100 RP=/home/ubuntu22/gem5/.venvs/router-trace/bin/python
export PYTHONPATH=$F:$PWD:$S:$J:$C:$S/simulator:$S/die_model:$S/hbm_domain:$S/cosimulation
export SYS00_OUT=$R V3=$W ARROW_SITE=/home/ubuntu22/gem5/.venvs/router-trace/lib/python3.10/site-packages
export Q=$(mktemp -d "$S/experiments/SYS-EXP-00C/replay-XXXXXXXX")
export TMP="$Q-work" FINAL="$R" SRCGPU="$D"
mkdir "$TMP" "$Q/logs"
export PYTHONPATH="$I:$PYTHONPATH" MPLCONFIGDIR="$TMP/mpl" MPLBACKEND=Agg HOME_C="$TMP"
echo "$Q"
bash "$I/protect.sh" before
python "$I/init.py"
bash "$I/legacy.sh" >"$Q/logs/legacy.log" 2>&1
bash "$I/verify_stage.sh"
bash "$I/repeat.sh"
bash "$I/protect.sh" after
python "$I/figures.py"
bash "$I/package.sh"
if test -f "$here/deterministic_reproduction.json";then
 (cd "$Q"; python - "$here" <<'PY'
from cutil import *
for k,v in read(Path(sys.argv[1])/'deterministic_reproduction.json')['sha256'].items():assert sha(Q/k)==v,k
print('Compared with published run: PASS')
PY
 )
fi
echo "Verified $Q"
