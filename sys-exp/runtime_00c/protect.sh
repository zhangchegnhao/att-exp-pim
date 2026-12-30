set -euo pipefail
bash "$S/snapshot.sh" "$Q/$1"
python - "$Q/$1/history.sha256" <<'PY'
import os,sys,hashlib
from pathlib import Path
cache={}
with open(sys.argv[1],'w') as out:
 for name in ['S','G']:
  for p in sorted(Path(os.environ[name]).rglob('*')):
   if 'SYS-EXP-00C' in p.parts or 'runtime_00c' in p.parts or not p.is_file():continue
   k=p.stat().st_dev,p.stat().st_ino
   if k not in cache:
    h=hashlib.sha256()
    with p.open('rb') as f:
     for b in iter(lambda:f.read(1048576),b''):h.update(b)
    cache[k]=h.hexdigest()
   print(cache[k],p,file=out)
PY
if test "$1" = after;then diff -rq "$Q/before" "$Q/after";fi
