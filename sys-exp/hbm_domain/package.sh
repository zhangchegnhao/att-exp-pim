source "$(dirname "$0")/env.sh"
mkdir -p "$B/source"
cp "$Y/"*.{py,sh,hpp,inc,yaml} "$B/source/"
cp "$Y/run.sh" "$B/reproduce.sh"
(cd "$B/source";sha256sum * > "$B/source.sha256")
python "$Y/report.py"
(cd "$B"; find . -type f ! -name artifact_checksums.sha256 -print0|LC_ALL=C sort -z|xargs -0 sha256sum >artifact_checksums.sha256; sha256sum --quiet -c artifact_checksums.sha256)
