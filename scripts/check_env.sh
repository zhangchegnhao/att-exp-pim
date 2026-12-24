#!/usr/bin/env bash
set -eu
export LC_ALL=C
cat /etc/os-release
uname -a
id
lscpu | grep -E '^(Architecture|CPU\(s\)|Model name|Core\(s\)|Socket\(s\))'
nproc
free -h
df -h .
for t in gcc g++ gcc-12 g++-12 clang clang++ cmake make git python3 patch; do
  "$t" --version | sed -n '1p'
done
if ! timeout 15 git ls-remote https://github.com/scale-snu/LLMSimulator.git HEAD; then echo 'BLOCKED GitHub'; fi
if ! curl -fsSI --max-time 15 https://huggingface.co >/dev/null; then echo 'BLOCKED Hugging Face'; fi
