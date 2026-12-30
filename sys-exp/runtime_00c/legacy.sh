set -euo pipefail
(cd "$R";sha256sum --quiet -c artifact_checksums.sha256)
(cd "$G";sha256sum -c *.sha256)
(cd "$D";sha256sum --quiet -c artifact_checksums.sha256)
R=$TMP/legacy W=$TMP bash "$F/regress.sh" &
pid=$!
W=$TMP bash "$F/recheck.sh" >"$Q/logs/recheck"
(
 export R=$TMP/second SYS00_OUT=$TMP/second
 python "$F/gpu_final.py"
 python "$F/graphs.py"
 bash "$F/analysis.sh"
)
wait "$pid"
python - <<'PY'
from util_final import *
tmp=Path(os.environ['TMP']);q=Path(os.environ['Q']);l=tmp/'legacy/history';m=read(R/'deterministic_reproduction.json')['sha256']
for n,v in m.items():assert sha(tmp/'second'/n)==sha(R/n)==v,n
reg=read(l/'rebuild/regression_results.json')
assert reg['status']=='PASS' and sum(reg['tests'].values())==460 and (l/'logs/rebuild.log').read_text().strip()=='PASS 66'
for k in read(R/'regression_results.json')['B3_matches']:assert sha(l/(k+'.json'))==sha(H/(k+'.json'))
shutil.copy(l/'rebuild/regression/legacy/logs/regression.log',q/'logs/history.log')
(q/'regression_results.json').write_text(json.dumps(dict(**{**reg,'log':'logs/history.log'},B2=66,B3=list(read(R/'regression_results.json')['B3_matches']),FINAL=len(m),FINAL_files=m),indent=2))
PY
