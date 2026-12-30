set -euo pipefail
h=$S/hbm_domain
b=$O/legacy
t=$T/legacy
bash "$h/regress.sh" "$b" "$t" >"$b/logs/regression.log" 2>&1 &
pid=$!
bash "$h/build.sh" "$b" "$t" >"$b/logs/build.log" 2>&1
bash "$h/measure.sh" "$b" "$t"
wait "$pid"
(source "$h/env.sh" "$b" "$t"; COMPARE_WITH="$P" python "$h/check.py")
