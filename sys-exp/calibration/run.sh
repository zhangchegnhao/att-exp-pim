#!/usr/bin/env bash
set -euo pipefail
unset PYTHONOPTIMIZE
here=$(cd "$(dirname "$0")" && pwd)
if test -f "$here/source.sha256";then
  C=$(realpath "$here/../../../calibration")
  (cd "$C";sha256sum --quiet -c "$here/source.sha256")
else
  C=$here
fi
S=$(realpath "$C/..")
P=$S/experiments/SYS-EXP-00B-1A/run01
Z=$S/experiments/SYS-EXP-00B-1B/run01
U=$S/experiments/SYS-EXP-00/audit-01
B0=$S/experiments/SYS-EXP-00B-0/run01
O=$S/experiments/SYS-EXP-00B-2/run01
J=$S/static_placement
V3=$(mktemp -d)
H=$S/experiments/SYS-EXP-00B-3/$(date -u +replay-%Y%m%dT%H%M%S%NZ)
export C S P Z U B0 O J V3 H PYTHONDONTWRITEBYTECODE=1
cd "$S/../moe-pim-research"
export PATH="$PWD/.venv/bin:$PATH"
mkdir "$H";mkdir "$H/logs"
echo "$H" "$V3"
bash "$C/guard.sh" before
bash "$C/regress.sh" > "$H/logs/rebuild.log" 2>&1
bash "$C/diagnose.sh"
bash "$C/guard.sh" after
bash "$C/package.sh"
