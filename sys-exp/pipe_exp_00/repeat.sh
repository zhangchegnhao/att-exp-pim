set -euo pipefail
pub=$Q
export Q=$TMP/repeat
mkdir "$Q"
cp "$pub"/{communication_scenarios.yaml,assumptions.yaml,gates.json} "$Q"
python -u "$PX/replay.py"
python - "$pub" <<'PY'
from waves import *
pub=Path(sys.argv[1])
result={p.name:sha(p) for p in sorted(Q.iterdir()) if p.name.startswith('K') or p.name in ('layer_first.json','full_replays.json')}
assert len(result)==26
for name,h in result.items():assert sha(pub/name)==h,name
(pub/'repeat_check.json').write_text(json.dumps(dict(status='PASS',sha256=result),indent=2)+'\n')
PY
