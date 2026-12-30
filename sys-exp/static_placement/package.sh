set -euo pipefail
source "$S/hbm_domain/env.sh" "$O" "$T"
mkdir -p "$O/source"
cp "$J"/*.{py,sh,sha256} "$O/source/"
cp "$J/run.sh" "$O/reproduce.sh"
(cd "$O/source";LC_ALL=C sha256sum * >"$O/source.sha256")
(cd "$O"; sha256sum --quiet -c "$J/core.sha256")
(cd "$COMPARE_02"; sha256sum --quiet -c "$J/core.sha256")
python "$J/plots.py"
python "$J/report.py"
python "$J/finish.py"
(cd "$O";find . -type f ! -path ./artifact_checksums.sha256 -print0|LC_ALL=C sort -z|xargs -0 sha256sum >artifact_checksums.sha256;sha256sum --quiet -c artifact_checksums.sha256)
