source "$(dirname "$0")/env.sh"
bash ../sys-exp/snapshot.sh "$B/$3"
find ../sys-exp -type f ! -path '*/SYS-EXP-00B-1A/*' ! -path '*/hbm_domain/*' -print0|sort -z|xargs -0 sha256sum >"$B/$3/sys.sha256"
(cd "$OLD";sha256sum --quiet -c artifact_checksums.sha256)
(cd "$U";sha256sum --quiet -c artifact_checksums.sha256)
(cd "$X";sha256sum --quiet -c "$OLD/source.sha256")
