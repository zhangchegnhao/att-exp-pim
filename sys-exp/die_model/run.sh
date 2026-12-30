#!/usr/bin/env bash
set -euo pipefail
J=$(cd "$(dirname "$0")" && pwd)
if [[ ! -f "$J/base.py" ]];then
  here=$J
  J=$(realpath "$here/../../../die_model")
  (cd "$J";sha256sum --quiet -c "$here/source.sha256")
fi
S=$(realpath "$J/..")
P="$S/experiments/SYS-EXP-00B-1A/run01"
U="$S/experiments/SYS-EXP-00/audit-01"
O="$S/experiments/SYS-EXP-00B-1B/$(date -u +replay-%Y%m%dT%H%M%S%NZ)"
T=$(mktemp -d)
export S P J O T U PYTHONDONTWRITEBYTECODE=1
cd "$S/../moe-pim-research"
echo "$O" "$T"
mkdir "$O";mkdir -p "$O"/{logs,legacy/logs} "$T"/legacy
bash "$J/snapshot.sh" before
bash "$J/legacy.sh" > "$O/logs/legacy.log" 2>&1 &
pid=$!
source "$S/hbm_domain/env.sh" "$O" "$T"
python "$J/resources_1b.py"
python "$J/extend.py"
diff -u "$S/hbm_domain/domain.hpp" "$T/ext/domain.hpp" >"$O/logs/domain.diff" || test $? = 1
bash "$T/ext/build.sh" "$O" "$T" >"$O/logs/build.log" 2>&1
python "$J/capacity.py" > "$O/logs/capacity.log"
python "$J/simulate.py" boundary diagnostic traffic > "$O/logs/measure.log" 2>&1
python "$J/simulate.py" run_pu > "$O/logs/pu.log" 2>&1
wait "$pid"
bash "$J/snapshot.sh" after
bash "$J/package.sh"

