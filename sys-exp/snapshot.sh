#!/bin/bash
set -euo pipefail
mkdir "$1"
git status --porcelain > "$1/status"
git rev-parse HEAD > "$1/head"
git diff HEAD -- . ':!sys-exp' > "$1/tracked.diff"
find . \( -name .git -o -name .venv -o -name sys-exp -o -name __pycache__ \) -prune -o -type f -print0 | LC_ALL=C.UTF-8 sort -z | xargs -0 sha256sum > "$1/files.sha256"
