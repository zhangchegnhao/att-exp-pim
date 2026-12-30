set -euo pipefail
export O=$OLD_TMP/legacy/history/rebuild/regression
source "$S/hbm_domain/env.sh" "$O" "$OLD_TMP/build/rebuild/regression"
export PYTHONPATH="$X3:$N:$I:$S/die_model:$C:$F:$PYTHONPATH"
export MPLCONFIGDIR="$TMP/mpl"
if [[ "$1" == /* ]]; then entry="$1"; else entry="$X3/$1";fi
python -u "$entry" "${@:2}"
