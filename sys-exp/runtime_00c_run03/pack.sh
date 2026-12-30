set -euo pipefail
mkdir -p "$Q/source"
cp -R "$X3/." "$Q/source/"
cp "$X3/reproduce.sh" "$Q/reproduce.sh"
chmod +x "$Q/reproduce.sh"
for file in "$Q"/source/*.sh; do bash -n "$file"; done
python - <<'PY'
from verify3 import *
import re,ast
for p in Q.rglob('*.py'):ast.parse(p.read_text())
for p in Q.rglob('*.json'):read(p)
for p in Q.rglob('*.yaml'):yaml.safe_load(p.read_text())
for f in (X3/'required.txt').read_text().splitlines():
 if f!='artifact_checksums.sha256':assert (Q/f).exists() and (Q/f).stat().st_size>0,f
for p in Q.glob('*.md'):
 for href in re.findall(r'\]\(([^)]+)\)',p.read_text()):assert (Q/href).exists(),href
assert len(j('integration_readiness_v3')['decisions'])==11
for k,h in j('deterministic_reproduction')['sha256'].items():assert digest(Q/k)==h,k
assert all(sha(f)==sha(Q/'source'/f.relative_to(X3)) for f in X3.rglob('*') if f.is_file())
assert j('source_protection')['before_equals_after']
PY
(cd "$Q";find . -type f ! -name artifact_checksums.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >artifact_checksums.sha256)
bash "$Q/reproduce.sh" --verify
wc -l "$Q/artifact_checksums.sha256"
