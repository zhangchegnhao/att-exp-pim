set -euo pipefail
python "$I/acceptance.py"
python "$I/report.py"
mkdir -p "$Q/source"
cp "$I"/*.py "$I"/*.sh "$I"/*.md "$I/assumptions.yaml" "$Q/source/"
cp "$I/reproduce.sh" "$Q/"
chmod +x "$Q/reproduce.sh"
for n in system_runtime multi_stack_runtime att_context_manager exp_task_admission;do cp "$I/$n.py" "$Q/";done
(cd "$Q"
 find . -type f ! -name artifact_checksums.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > artifact_checksums.sha256
 sha256sum --quiet -c artifact_checksums.sha256
)
