set -euo pipefail
export O=$O/regression T=$T/regression J=$S/die_model
bash "$J/legacy.sh" > "$O/logs-legacy.log" 2>&1 &
pid=$!
source "$S/hbm_domain/env.sh" "$O" "$T"
mkdir -p "$O/logs"
python "$J/resources_1b.py"
python "$J/extend.py"
bash "$T/ext/build.sh" "$O" "$T" >"$O/logs/build.log" 2>&1
python "$J/capacity.py" > "$O/logs/capacity.log"
python "$J/simulate.py" boundary diagnostic traffic > "$O/logs/measure.log" 2>&1
python "$J/simulate.py" run_pu > "$O/logs/pu.log" 2>&1
wait "$pid"
PYTHONPATH="$J:$PYTHONPATH" python - <<'PY'
from base import *
ref=Path(os.environ['Z'])
checks=load(ref/'replay_comparison.json')['sha256']
for k,v in checks.items():assert sha(o/k)==v==sha(ref/k),k
save('matches.json',checks)
PY
