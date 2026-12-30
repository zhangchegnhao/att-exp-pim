set -euo pipefail
bash "$S/snapshot.sh" "$O/$1"
find "$S" -type f ! -path '*/SYS-EXP-00B-2/*' ! -path '*/static_placement/*' -print0|LC_ALL=C sort -z|xargs -0 sha256sum >"$O/$1/system.sha256"
(cd "$P";sha256sum --quiet -c artifact_checksums.sha256)
(cd "$S/hbm_domain";sha256sum --quiet -c "$P/source.sha256")
(cd "$S/experiments/SYS-EXP-00B-0/run01";sha256sum --quiet -c artifact_checksums.sha256)
(cd "$S/experiments/SYS-EXP-00/audit-01";sha256sum --quiet -c artifact_checksums.sha256)
if [ "$1" = after ];then diff -rq "$O/before" "$O/after";fi
(cd "$Z";sha256sum --quiet -c artifact_checksums.sha256)
(cd "$S/die_model";sha256sum --quiet -c "$Z/source.sha256")
