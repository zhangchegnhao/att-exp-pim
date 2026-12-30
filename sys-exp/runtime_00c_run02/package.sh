#!/usr/bin/env bash
set -euo pipefail
python "$N/protect02.py"
python "$N/figures02.py"
python "$N/report02.py"
mkdir -p "$Q/source" "$Q/fast_mode_backend"
cp -R "$N/." "$Q/source/"
cp -R "$N/fast_mode_backend/." "$Q/fast_mode_backend/"
cp "$N/reproduce.sh" "$Q/"
chmod +x "$Q/reproduce.sh"
python "$N/verify02.py"
(cd "$Q";find . -type f ! -name artifact_checksums.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >artifact_checksums.sha256)
bash "$Q/reproduce.sh" --verify
