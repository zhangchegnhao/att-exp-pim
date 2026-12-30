set -euo pipefail
bash "$S/snapshot.sh" "$H/$1"
find "$S" -type f ! -path '*/experiments/SYS-EXP-00B-3/*' ! -path '*/sys-exp/calibration/*' -print0|LC_ALL=C sort -z|xargs -0 sha256sum > "$H/$1/prior.sha256"
for dir in "$U" "$B0" "$P" "$Z" "$O";do (cd "$dir";sha256sum --quiet -c artifact_checksums.sha256);done
(cd "$J";sha256sum --quiet -c "$O/source.sha256")
if test "$1" = after;then diff -rq "$H/before" "$H/after";fi
