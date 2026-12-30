set -euo pipefail
export PRIOR=$O O=$H/rebuild/regression
source "$S/hbm_domain/env.sh" "$O" "$V3/rebuild/regression"
PYTHONPATH="$S/die_model:$PYTHONPATH" python "$C/backend.py"
