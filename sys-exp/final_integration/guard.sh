set -euo pipefail
bash "$S/snapshot.sh" "$R/$1"
find "$S" "$G" -type f ! -path '*/experiments/SYS-EXP-00B-FINAL/*' ! -path '*/sys-exp/final_integration/*' -print0|LC_ALL=C sort -z|xargs -0 sha256sum > "$R/$1/prior.sha256"
for dir in "$U" "$B0" "$P" "$Z" "$O" "$H";do (cd "$dir";sha256sum --quiet -c artifact_checksums.sha256);done
if test "$1" = after;then diff -rq "$R/before" "$R/after";fi
