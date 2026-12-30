#!/bin/bash
set -eu
for d in att_dram/tests tests; do
  dest="$SYS00_OUT/logs/$1-${d//\//-}.txt"
  python -B -m unittest discover -v -s "$d" > "$dest" 2>&1 || { tail -30 "$dest"; exit 1; }
  tail -4 "$dest"
done
dest="$SYS00_OUT/logs/$1-att-extra.txt"
python -B -m unittest -v att_dram.microarchitecture.test_simulator att_dram.memory.test_memory > "$dest" 2>&1 || { tail -30 "$dest"; exit 1; }
tail -4 "$dest"
