#!/usr/bin/env bash
set -euo pipefail
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
if test -f "$here/source.sha256"; then
  J=$(realpath "$here/../../../static_placement")
  (cd "$J"; sha256sum --quiet -c "$here/source.sha256")
  export COMPARE_02=$here
else
  J=$here
  export COMPARE_02=$(realpath "$J/../experiments/SYS-EXP-00B-2/run01")
fi
S=$(realpath "$J/..")
P=$S/experiments/SYS-EXP-00B-1A/run01
Z=$S/experiments/SYS-EXP-00B-1B/run01
U=$S/experiments/SYS-EXP-00/audit-01
O=$S/experiments/SYS-EXP-00B-2/$(date -u +replay-%Y%m%dT%H%M%S%NZ)
T=$(mktemp -d)
export S J U P Z O T PYTHONDONTWRITEBYTECODE=1
cd "$S/../moe-pim-research"
echo "$O" "$T"
mkdir "$O";mkdir -p "$O"/{logs,regression/legacy/logs} "$T"/regression/legacy
bash "$J/protect.sh" before
bash "$J/regress.sh" > "$O/logs/regress.log" 2>&1 &
pid=$!
bash "$J/compute.sh"
wait "$pid"
bash "$J/probe.sh"
source "$S/hbm_domain/env.sh" "$O" "$T"
python "$J/verify.py"
bash "$J/protect.sh" after
bash "$J/package.sh"
