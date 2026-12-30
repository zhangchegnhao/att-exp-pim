set -euo pipefail
export O=$TMP/legacy/history/rebuild/regression
source "$S/hbm_domain/env.sh" "$O" "$TMP/build/rebuild/regression"
export PYTHONPATH="$I:$S/die_model:$C:$F:$PYTHONPATH"
python -u "$I/$1"
