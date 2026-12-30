source "$(dirname "$0")/env.sh"
export PP="$T/bridge/ramulator_bridge"
mkdir -p "$PP" "$T/bridge/third_party/attacc_simulator/ramulator2"
cp "$R/attacc_bank.yaml" "$T/bridge/third_party/attacc_simulator/ramulator2/"
python - <<'PY'
from pathlib import Path
import os
p=Path(os.environ['PP'])
h=Path('ramulator_bridge/ecg_stream.h').read_text().replace('struct Fragment {','struct Fragment {').replace('AddrVec_t addr;','AddrVec_t addr; int domain_id=0;').replace('max_trace_rows=50000','max_trace_rows=400000')
(p/'ecg_stream.h').write_text(h)
s=Path('ramulator_bridge/ecg.cpp').read_text()
s=s[:s.index('#include "ecg_stream.h"')].replace('Device* device(const char* file){return new Device(file);}','')
(p/'binding.cpp').write_text(s+'#include "domain.hpp"\n#include "ecg_stream.h"\n#include "stream.inc"\n')
PY
diff -u ramulator_bridge/ecg_stream.h "$PP/ecg_stream.h" >"$B/logs/fifo.diff" || test $? = 1
diff -u ramulator_bridge/ecg.cpp "$PP/binding.cpp" >"$B/logs/bridge.diff" || test $? = 1
g++ -std=c++20 -O3 -g0 -DSPDLOG_COMPILED_LIB -I"$R/src" -I"$R/ext/yaml-cpp/include" -I"$R/ext/spdlog/include" -I"$R/ext/argparse/include" -I"$Y" -fPIC -shared "$PP/binding.cpp" -o "$PP/libdie.so" -L"$R" -Wl,-rpath,"$R" -lramulator
