source "$(dirname "$0")/env.sh"
cp "$X/reproduce.sh" "$D/"
mkdir -p "$D/source"
cp "$X/"*.{sh,py,cpp,yaml} "$D/source/"
(cd "$D/source"; sha256sum * > "$D/source.sha256")
python "$X/report.py"
(cd "$D"; find . -type f ! -name artifact_checksums.sha256 -print0|LC_ALL=C sort -z|xargs -0 sha256sum >artifact_checksums.sha256
sha256sum --quiet -c artifact_checksums.sha256)
