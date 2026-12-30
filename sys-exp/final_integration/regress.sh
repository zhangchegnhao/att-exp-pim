set -euo pipefail
export H=$R/history V3=$W/build
mkdir -p "$H/logs" "$V3"
bash "$C/regress.sh" > "$H/logs/rebuild.log" 2>&1
bash "$C/diagnose.sh" > "$H/logs/diagnose.log" 2>&1
