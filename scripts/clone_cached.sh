#!/usr/bin/env bash
# Optional offline bootstrap. Only read Git objects from a local upstream mirror.
set -euo pipefail
cd "$(dirname "$0")/.."
src=$(realpath "$1")
name=$2
case "$name" in
  LLMSimulator) ram=src/dram/ramulator2; rev=419252761fbdb95b789778a02256d458a5537ec7 ;;
  attacc_simulator) ram=ramulator2; rev=c60005143a6b492d7ef83231723386478b59a506 ;;
  *) exit 2 ;;
esac
src=$src/$name
git clone --no-hardlinks "$src" "third_party/$name"
cd "third_party/$name"
git checkout --detach "$rev"
git remote set-url origin "https://github.com/scale-snu/$name.git"
git submodule init
git -c protocol.file.allow=always -c "submodule.$ram.url=$src/$ram" submodule update --init
git -C "$ram" remote set-url origin https://github.com/CMU-SAFARI/ramulator2.git
git submodule status
for pair in argparse:v2.9 spdlog:v1.11.0 yaml-cpp:yaml-cpp-0.7.0; do
  dep=${pair%:*}
  dest=$ram/ext/$dep
  git clone --no-hardlinks --branch "${pair#*:}" "$src/$dest" "$dest"
  git -C "$dest" remote set-url origin "$(git -C "$src/$dest" remote get-url origin)"
done
