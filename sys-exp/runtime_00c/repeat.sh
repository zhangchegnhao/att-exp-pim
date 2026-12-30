set -euo pipefail
orig=$Q
export Q=$TMP/repeat
mkdir "$Q" "$Q/logs"
cp "$orig"/{regression_results.json,assumptions.yaml,communication_scenarios.yaml} "$Q"
bash "$I/verify_stage.sh"
