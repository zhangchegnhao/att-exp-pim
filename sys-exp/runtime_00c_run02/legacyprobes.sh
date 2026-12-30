set -euo pipefail
# Baseline fixtures are explicitly segregated from proposed physical bindings.
for job in links joint cross_stack; do
 bash "$N/native.sh" "$I/$job.py" >"$Q/logs/$job" 2>&1
done
python "$I/precision.py"
python "$I/negative_runtime.py"
