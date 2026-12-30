set -euo pipefail
export Y=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export B=$(realpath "$1") TMPD=$(realpath "$2")
source "$Y/../cosimulation/env.sh" "$B" "$TMPD"
export OLD="$X/../experiments/SYS-EXP-00B-0/run01"
export PYTHONPATH="$Y:$PYTHONPATH"
