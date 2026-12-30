set -euo pipefail
source "$S/hbm_domain/env.sh" "$OLD_TMP/legacy/history/rebuild/regression" "$OLD_TMP/build/rebuild/regression"
export PP="$TMP/obsbuild/bridge/ramulator_bridge"
mkdir -p "$PP"
cp "$TMP/fastbuild/bridge/ramulator_bridge/"{binding.cpp,ecg_stream.h,domain.hpp} "$PP"
sed -i '/static_assert(sizeof(Reply)/a static vector<Reply> observed;' "$PP/domain.hpp"
sed -i '/stats.qwait+=t-r.accepted/i\            observed.push_back(r);' "$PP/domain.hpp"
cat "$PX/joint.inc" >>"$PP/binding.cpp"
g++ -std=c++20 -O3 -g0 -DSPDLOG_COMPILED_LIB -I"$R/src" -I"$R/ext/yaml-cpp/include" -I"$R/ext/spdlog/include" -I"$R/ext/argparse/include" -I"$Y" -fPIC -shared "$PP/binding.cpp" -o "$PP/libdie.so" -L"$R" -Wl,-rpath,"$R" -lramulator

