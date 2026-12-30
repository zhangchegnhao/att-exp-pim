set -euo pipefail
python "$I/gpu.py"
python "$I/exp_task_admission.py"
for name in multi_stack_runtime links native_exp native_att barrier joint cross_stack;do
 bash "$I/native.sh" "$name.py" >"$Q/logs/$name"
done
python -u "$I/replay.py" >"$Q/logs/replay"
for name in negative_runtime precision capacity metrics;do python "$I/$name.py";done
