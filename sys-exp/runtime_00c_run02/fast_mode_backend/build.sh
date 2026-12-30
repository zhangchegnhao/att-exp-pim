set -euo pipefail
source "$S/hbm_domain/env.sh" "$OLD_TMP/legacy/history/rebuild/regression" "$OLD_TMP/build/rebuild/regression"
kind=${1:-fast}
export PP="$TMP/${kind}build/bridge/ramulator_bridge"
mkdir -p "$PP"
cp "$T/bridge/ramulator_bridge/"{binding.cpp,ecg_stream.h} "$PP"
if test "$kind" = meter; then python "$N/fast_mode_backend/meter.py";else python "$N/fast_mode_backend/build.py";fi
g++ -std=c++20 -O3 -g0 -DSPDLOG_COMPILED_LIB -I"$R/src" -I"$R/ext/yaml-cpp/include" -I"$R/ext/spdlog/include" -I"$R/ext/argparse/include" -I"$Y" -fPIC -shared "$PP/binding.cpp" -o "$PP/libdie.so" -L"$R" -Wl,-rpath,"$R" -lramulator
