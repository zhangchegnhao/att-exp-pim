set -euo pipefail
export PRIOR=$O O=$R
python "$F/deploy.py"
mkdir -p "$R/workspace"
H=$R/workspace python "$C/workspace.py"
