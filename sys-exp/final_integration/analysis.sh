set -euo pipefail
python "$F/distribution.py"
python "$F/capacity_final.py"
python "$F/coverage_final.py"
