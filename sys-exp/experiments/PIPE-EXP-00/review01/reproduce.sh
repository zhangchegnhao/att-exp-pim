#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c artifact_checksums.sha256
bash ../run01/reproduce.sh --verify
if [[ "${1:-}" == --verify ]]; then exit 0; fi
dest=$(mktemp -d)
trap 'rm -rf -- "$dest"' EXIT
python3 -I review.py "$dest"
for name in layer_intervals.csv boundary_summary.csv checks.json; do
    cmp "$name" "$dest/$name"
done
echo 'PASS offline PIPE-EXP-00 audit, bit-for-bit'
