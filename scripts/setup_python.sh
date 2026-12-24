#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
cat > .venv/lib/python3.10/site-packages/research-cache.pth <<PATHS
/home/ubuntu22/sim/results/cent_reproduction/20260718_152615/venv/lib/python3.10/site-packages
/usr/lib/python3/dist-packages
PATHS
.venv/bin/python -m pip freeze > logs/python_versions.txt
