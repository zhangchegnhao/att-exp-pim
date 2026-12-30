#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
Y="$here"
if [[ ! -e "$here/env.sh" ]];then Y=$(realpath "$here/../../../hbm_domain"); (cd "$Y";sha256sum --quiet -c "$here/source.sha256");fi
B="$Y/../experiments/SYS-EXP-00B-1A/$(date -u +replay-%Y%m%dT%H%M%S%NZ)"
mkdir "$B"
T=$(mktemp -d)
echo "Output $B"
source "$Y/env.sh" "$B" "$T"
mkdir "$B/logs"
bash "$Y/protect.sh" "$B" "$T" before
bash "$Y/regress.sh" "$B" "$T" >"$B/logs/regression.log" 2>&1 &
pid=$!
bash "$Y/build.sh" "$B" "$T" >"$B/logs/build.log" 2>&1
bash "$Y/measure.sh" "$B" "$T"
wait "$pid"
bash "$Y/finish.sh" "$B" "$T"
