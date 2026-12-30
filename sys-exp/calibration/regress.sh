set -euo pipefail
export O=$H/rebuild T=$V3/rebuild
mkdir -p "$O"/{logs,regression/legacy/logs} "$T"/regression/legacy
bash "$J/regress.sh" > "$O/logs/regress.log" 2>&1 &
pid=$!
bash "$J/compute.sh"
wait "$pid"
bash "$J/probe.sh"
source "$S/hbm_domain/env.sh" "$O" "$T"
python "$J/verify.py"
(cd "$O"; sha256sum --quiet -c "$J/core.sha256")
echo "PASS 66"
