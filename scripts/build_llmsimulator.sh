#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee logs/build_llmsimulator.log) 2>&1
set -x
repo=third_party/LLMSimulator
if [[ ! -d $repo/.git ]]; then
  git clone https://github.com/scale-snu/LLMSimulator.git "$repo"
fi
cd "$repo"
rev=419252761fbdb95b789778a02256d458a5537ec7
if [[ $(git rev-parse HEAD) != "$rev" ]]; then git checkout --detach "$rev"; fi
git remote set-url origin https://github.com/scale-snu/LLMSimulator.git
ram=src/dram/ramulator2
git submodule update --init --recursive
(
  cd "$ram"
  patch=../../../patch/ramulator2_pim.patch
  if git apply --reverse --check "$patch" 2>/dev/null; then
    echo 'PIM patch already applied'
  else
    git apply --check "$patch"
    git apply "$patch"
    git apply --reverse --check "$patch"
  fi
)
cmake -S . -B build "$@"
cmake --build build --parallel "${JOBS:-4}"
test -x build/run
