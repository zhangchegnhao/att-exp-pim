set -euo pipefail
(cd "$A1"; sha256sum --quiet -c artifact_checksums.sha256)
bash "$S/snapshot.sh" "$V/$1"
for dir in "$A1" "$OLD_I" "$OLD_TMP" "$G" "$R" "$SRCGPU" "$Z" "$S/hbm_domain" "$S/simulator" "$S/calibration" "$F"; do
 find "$dir" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
done >"$V/$1/protected.sha256"
if test "$1" = after;then diff -rq "$V/before" "$V/after";fi
