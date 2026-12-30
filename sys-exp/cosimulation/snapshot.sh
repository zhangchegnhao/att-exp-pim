source "$(dirname "$0")/env.sh"
p="$D/$3"
bash ../sys-exp/snapshot.sh "$p"
find ../sys-exp -type f ! -path '*/SYS-EXP-00B-0/*' ! -path '*/cosimulation/*' -print0 |sort -z|xargs -0 sha256sum > "$p/sys.sha256"
for root in "$V" "$W";do
(cd "$root";find . -name .git -prune -o -type f -print0 |sort -z|xargs -0 sha256sum) >"$p/$(basename "$(dirname "$root")").sha256"
done
