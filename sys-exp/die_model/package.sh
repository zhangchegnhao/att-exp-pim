set -euo pipefail
mkdir -p "$O/source"
cp "$J"/*.{py,sh} "$O/source/"
cp "$J/run.sh" "$O/reproduce.sh"
(cd "$O/source";sha256sum * >"$O/source.sha256")
python "$J/analysis_1b.py"
python "$J/figures.py"
python "$J/report_1b.py"
(cd "$O";find . -type f ! -name artifact_checksums.sha256 -print0|LC_ALL=C sort -z|xargs -0 sha256sum >artifact_checksums.sha256;sha256sum --quiet -c artifact_checksums.sha256)

