set -eu
for k in exp att; do
 for pair in 'fast train' 'fast blind' 'fast bypass' 'fast slow' 'detail train'; do
  read -r level part <<< "$pair"
  if test -e "$Q/${k}_${level}_${part}_cost.json";then continue;fi
  bash "$X3/native.sh" native3.py "$k" "$level" "$part" >"$TMP/${k}_${level}_${part}.log" 2>&1 || { tail -20 "$TMP/${k}_${level}_${part}.log"; exit 1; }
 done
done
