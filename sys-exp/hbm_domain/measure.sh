source "$(dirname "$0")/env.sh"
ulimit -c 0
echo 'stage,wall_s,max_RSS_KiB' >"$B/host_runtime.csv"
for stage in core tests_domain att_port expert_port system_run;do
  /usr/bin/time -a -o "$B/host_runtime.csv" -f "$stage,%e,%M" python "$Y/$stage.py" > "$B/logs/$stage.run.log" 2>&1
done
