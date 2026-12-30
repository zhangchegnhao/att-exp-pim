set -euo pipefail
source "$S/hbm_domain/env.sh" "$O" "$T"
unset PYTHONOPTIMIZE
for step in prepare weights synthetic lifecycle kv physical budget dispatch;do
    python "$J/$step.py" > "$O/logs/$step.log"
done
