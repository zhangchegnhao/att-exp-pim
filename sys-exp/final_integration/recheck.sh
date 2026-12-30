set -euo pipefail
export R=$W/second SYS00_OUT=$W/second
mkdir -p "$R/logs"
python "$F/profile_final.py"
bash "$F/place.sh"
python "$F/trace_final.py"
