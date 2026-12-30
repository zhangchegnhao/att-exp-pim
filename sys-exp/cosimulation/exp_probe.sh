source "$(dirname "$0")/env.sh"
mkdir -p "$T/probe/third_party/attacc_simulator/ramulator2"
cp "$R/attacc_bank.yaml" "$T/probe/third_party/attacc_simulator/ramulator2/"
mkdir -p "$T/probe/ramulator_bridge"
cp ramulator_bridge/{ecg.cpp,ecg_stream.h} "$T/probe/ramulator_bridge/"
p="$T/probe/ramulator_bridge"
# Extra return delay is a test fault only. Increase logging bound for three matrices.
sed -i -e 's/max_trace_rows=50000/max_trace_rows=400000/' -e 's/f.due=t+delay;/f.due=t+delay+Time(diagnostic_delay)*pu;/' -e '/^struct Fragment/i static int diagnostic_delay=0;\nextern "C" void set_probe_delay(int n){assert(n>=0);diagnostic_delay=n;}' "$p/ecg_stream.h"
diff -u ramulator_bridge/ecg_stream.h "$p/ecg_stream.h" >"$D/orig/exp_instrument.patch" || test $? = 1
g++ -std=c++20 -O3 -g0 -DSPDLOG_COMPILED_LIB -I"$R/src" -I"$R/ext/yaml-cpp/include" -I"$R/ext/spdlog/include" -I"$R/ext/argparse/include" -fPIC -shared "$p/ecg.cpp" -o "$p/libdie.so" -L"$R" -Wl,-rpath,"$R" -lramulator
