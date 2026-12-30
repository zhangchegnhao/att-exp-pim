set -euo pipefail
export OUT=$R O=$R/history/rebuild/regression
source "$S/hbm_domain/env.sh" "$O" "$W/build/rebuild/regression"
PYTHONPATH="$S/die_model:$PYTHONPATH" python "$F/local_backend.py"
