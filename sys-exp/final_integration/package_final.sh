set -euo pipefail
cp -r "$F" "$R/source"
cp "$F/reproduce.sh" "$R/reproduce.sh"
chmod +x "$R/reproduce.sh"
python "$F/report_final.py"
cd "$R"
find . -type f ! -path './artifact_checksums.sha256' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >artifact_checksums.sha256
sha256sum --quiet -c artifact_checksums.sha256
