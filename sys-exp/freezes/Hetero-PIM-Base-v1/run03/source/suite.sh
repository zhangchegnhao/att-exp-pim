set -euo pipefail
unset PYTHONOPTIMIZE
mkdir -p "$Q" "$TMP"
cp "$A2"/{gpu_latency_resolution_report.csv,gpu_latency_lookup_table_final.csv,communication_scenarios.yaml,assumptions.yaml} "$Q"
python "$X3/contract.py"
echo 'extra_blind: [K3-01, K4-00, K5-01]' >>"$Q/validation_plan.yaml"
bash "$X3/stream.sh"
python "$X3/physical.py"
python "$X3/scratch3.py"
python "$X3/endpoint3.py"
bash "$N/fast_mode_backend/build.sh" fast
bash "$X3/probes.sh"
bash "$X3/native.sh" extra.py
bash "$X3/native.sh" mixed.py
bash "$X3/native.sh" reference3.py
python "$X3/accept.py"
python "$X3/functional.py"
python "$X3/model3.py"
python "$X3/gpu3.py"
python "$X3/system3.py"
