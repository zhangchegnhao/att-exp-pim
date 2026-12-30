set -euo pipefail
bash "$A3/reproduce.sh" --verify
cp "$A3"/{communication_scenarios.yaml,assumptions.yaml} "$Q"
bash "$X3/stream.sh"
(
export Q="$TMP/check"
mkdir -p "$Q"
cp -r "$A3"/. "$Q"
python "$X3/ledger3.py"
python "$X3/ports3.py"
python "$X3/physical.py"
python "$X3/scratch3.py"
python - <<'PY'
from verify3 import *
a=Path(os.environ['A3'])
check()
for k,h in j('deterministic_reproduction')['sha256'].items():
 assert digest(a/k)==h,k
for k in 'port_regression independent_ledger_validation runtime_capacity_validation_v3 updated_ecg_slot_validation updated_physical_mapping_validation regression_results'.split():
 assert digest(Q/(k+'.json'))==digest(a/(k+'.json')),k
print('PASS regression')
PY
)
bash "$N/fast_mode_backend/build.sh" fast
