set -euo pipefail
cd "$G"
sha256sum -c *.sha256 > "$R/logs/external"
if ! test -d "$D";then tar --no-same-owner --zstd -xf SYS-EXP-GPU-A100.tar.zst -C "$W";fi
cd "$D"
sha256sum -c artifact_checksums.sha256 > "$R/logs/internal"
bash reproduce.sh > "$R/logs/offline"
