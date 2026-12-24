#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee logs/build_attacc.log) 2>&1
set -x
repo=third_party/attacc_simulator
if [[ ! -d $repo/.git ]]; then
  echo 'Clone the official repo and submodule before building' >&2
  exit 2
fi
cd "$repo"
git rev-parse HEAD
bash set_pim_ramulator.sh
cd ramulator2
if [[ ! -d ext/yaml-cpp ]]; then
  cp -a ../../LLMSimulator/src/dram/ramulator2/ext/yaml-cpp ext/yaml-cpp
fi
cmake -S . -B build -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build build --parallel "${JOBS:-4}"
cp build/ramulator2 ./ramulator2
cd ..
