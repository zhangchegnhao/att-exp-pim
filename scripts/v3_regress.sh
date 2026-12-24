#!/bin/bash
set -eo pipefail
D=$1
.venv/bin/python -m unittest tests.test_expert_pipeline tests.test_expert_validation tests.test_expert_v2 -v 2>&1 | tee "$D/regression.log" | tail -6
.venv/bin/python - "$D" <<'PY'
import sys,json
from pathlib import Path
from expert_sim import *
V=Path('results/expert_v2/20261215T123407850745847Z')
out={}
for name,T,B in [('balanced',18517,23616),('performance',18489,23072),('storage',18493,10784),('V1',18604,26880)]:
 c=load_config(V/(name+'.yaml') if name!='V1' else 'configs/expert_pu.yaml')
 r=ExpertSimulator(c).run()
 m=r.metrics
 print(name,m['total_cycles'],m['total_buffer_bytes'],m['total_storage_bytes'],m['communication_busy_cycles'])
 assert (m['total_cycles'],m['total_buffer_bytes'])==(T,B)
 out[name]=dict(config=r.config,metrics=m)
Path(sys.argv[1]+'/regression.json').write_text(json.dumps(out,indent=2))
PY
