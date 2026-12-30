#!/usr/bin/env bash
# Requires the same local workspace and cached dependencies. Each run has a new directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ -f "$here/env.sh" ]]; then X=$here; else X=$(realpath "$here/../../../cosimulation"); fi
if [[ -f "$here/source.sha256" ]]; then (cd "$X"; sha256sum --quiet -c "$here/source.sha256"); fi
D="$X/../experiments/SYS-EXP-00B-0/$(date -u +replay-%Y%m%dT%H%M%S%NZ)"
mkdir "$D"
T=$(mktemp -d)
echo "Results $D"
echo "Scratch $T"
source "$X/env.sh" "$D" "$T"
mkdir "$D/logs"
(cd "$U";sha256sum --quiet -c artifact_checksums.sha256)
bash "$X/snapshot.sh" "$D" "$T" before
python "$X/inventory.py"
bash -x "$X/original.sh" "$D" "$T" > "$D/logs/original.log" 2>&1
bash "$X/capture.sh" "$D" "$T"
bash "$X/build.sh" "$D" "$T" ddr > "$D/logs/build_ddr.log" 2>&1
python "$X/native.py" >"$D/logs/smoke.log" 2>&1
python "$X/audit.py"
python "$X/design.py"
bash "$X/build.sh" "$D" "$T" hbm > "$D/logs/build_hbm.log" 2>&1
for step in contracts diagnostics attention; do python "$X/$step.py" >"$D/logs/$step.log" 2>&1;done
bash "$X/exp_probe.sh" "$D" "$T" > "$D/logs/build_probe.log" 2>&1
for step in experts persist prototype; do python "$X/$step.py" >"$D/logs/$step.log" 2>&1;done
bash "$X/regress.sh" "$D" "$T" > "$D/logs/regress.log" 2>&1
for step in validate evidence figures;do python "$X/$step.py" >"$D/logs/$step.log" 2>&1;done
bash "$X/render.sh" "$D" "$T"
bash "$X/snapshot.sh" "$D" "$T" after
diff -rq "$D/before" "$D/after"
bash "$X/package.sh" "$D" "$T"
