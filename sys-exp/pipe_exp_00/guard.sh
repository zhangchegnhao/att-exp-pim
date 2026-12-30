set -euo pipefail
bash "$A3/reproduce.sh" --verify
(cd "$A2"; sha256sum --quiet -c artifact_checksums.sha256)
(cd "$A1"; sha256sum --quiet -c artifact_checksums.sha256)
bash "$S/snapshot.sh" "$Q/$1"
for dir in "$A3" "$X3" "$T3" "$T2" "$A2" "$N" "$S/die_model" "$J"  "$A1" "$OLD_I" "$OLD_TMP" "$G" "$R" "$SRCGPU" "$Z" "$S/hbm_domain" "$S/simulator" "$S/calibration" "$F"; do
 find "$dir" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
done >"$Q/$1/protected.sha256"
if test "$1" = after;then diff -rq "$Q/before" "$Q/after";fi
