set -euo pipefail
export OUT2="$O" O="$O/regression"
source "$S/hbm_domain/env.sh" "$O" "$T/regression"
PYTHONPATH="$S/die_model:$PYTHONPATH" python "$J/probes.py"
