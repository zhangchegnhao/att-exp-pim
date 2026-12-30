#!/usr/bin/env bash
set -euo pipefail
unset PYTHONOPTIMIZE
mkdir -p "$TMP" "$Q/logs"
python "$N/common02.py"
function run_native_case(){
 local name=$1
 shift
 bash "$N/native.sh" "$@" >"$Q/logs/$name" 2>&1 || { tail -c 900 "$Q/logs/$name";return 1; }
}
run_native_case probe_exp probe_exp.py
python "$N/endpoint.py"
run_native_case att probe_att.py
python "$N/att_audit.py"
python "$N/cap02.py"
python "$N/replay02.py" >"$Q/logs/replay" 2>&1
for m in plain profile logging detailed;do run_native_case "$m" bench02.py "$m";done
for m in meter fast;do
 bash "$N/fast_mode_backend/build.sh" "$m" >"$Q/logs/build_$m" 2>&1
 run_native_case "$m" bench02.py "$m"
done
for m in detailed fast;do run_native_case "check_$m" check_modes.py "$m";done
python "$N/validate_modes.py"
if test "${1:-}" = --long;then run_native_case long long_group.py;fi
python "$N/gpu02.py"
run_native_case comms comms02.py
bash "$N/legacyprobes.sh"
python "$N/boundaries.py"
python "$N/max_boundary.py"
python "$N/tagged_bytes.py"
python "$N/gates.py"
