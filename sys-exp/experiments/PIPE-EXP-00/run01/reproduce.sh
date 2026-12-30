#!/usr/bin/env bash
set -euo pipefail
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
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
export X3=$S/runtime_00c_run03 A2=$V Q=$S/experiments/SYS-EXP-00C/run03 TMP=$S/experiments/SYS-EXP-00C/work03
export PYTHONPATH=$X3:$PYTHONPATH MPLCONFIGDIR=$TMP/mpl
export A3=$Q T3=$TMP FZ=$S/freezes/Hetero-PIM-Base-v1 PX=$S/pipe_exp_00 Q=$S/experiments/PIPE-EXP-00/run01 TMP=$S/experiments/PIPE-EXP-00/work01
export PYTHONPATH=$PX:$PYTHONPATH MPLCONFIGDIR=$TMP/mpl
if ! test -f "$here/artifact_checksums.sha256";then here=$Q;fi
(cd "$here";sha256sum --quiet -c artifact_checksums.sha256)
(cd "$FZ";sha256sum --quiet -c artifact_checksums.sha256)
bash "$A3/reproduce.sh" --verify
if test "${1:-}" = --verify;then echo "PASS PIPE-EXP-00 + frozen archive + run03";exit 0;fi
export PX="$here/source"
export Q=$(mktemp -d "$S/experiments/PIPE-EXP-00/replay-XXXXXXXX")
export TMP="$Q-work"
mkdir "$TMP"
export PYTHONPATH="$PX:$PYTHONPATH" MPLCONFIGDIR="$TMP/mpl"
echo "$Q"
bash "$PX/guard.sh" before
bash "$PX/pre.sh"
cp "$PX/plan.yaml" "$Q/b1_baseline_spec.yaml"
bash "$PX/observe.sh"
for level in detail fast joint;do bash "$PX/native.sh" pu.py "$level";done
for level in detail fast;do bash "$PX/native.sh" stress.py "$level";done
python "$PX/validate.py"
python "$PX/audit.py"
bash "$PX/native.sh" extra.py joint
bash "$PX/meter.sh"
bash "$PX/native.sh" meter00.py fast
python "$PX/scope.py"
python "$PX/replay.py"
python "$PX/analysis00.py"
bash "$PX/repeat.sh"
bash "$PX/guard.sh" after
python "$PX/evidence.py"
python "$PX/charts.py"
python "$PX/pack.py" "$here"
bash "$Q/reproduce.sh" --verify
