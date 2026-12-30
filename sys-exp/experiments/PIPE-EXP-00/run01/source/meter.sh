set -euo pipefail
source "$S/hbm_domain/env.sh" "$OLD_TMP/legacy/history/rebuild/regression" "$OLD_TMP/build/rebuild/regression"
export PP="$TMP/measurebuild/bridge/ramulator_bridge"
mkdir -p "$PP"
cp "$TMP/fastbuild/bridge/ramulator_bridge/"{binding.cpp,ecg_stream.h,domain.hpp} "$PP"
python - <<'PY'
from pathlib import Path
import os
p=Path(os.environ['PP'])/'ecg_stream.h'
s=p.read_text()
assert s.count('operands(take,blocked);')==1
s='''static Time profile_count[32]{};
extern "C" void get_profile(Time* dst){copy_n(profile_count,32,dst);fill_n(profile_count,32,0);}
'''+s.replace('operands(take,blocked);','''operands(take,blocked);
      int mask_obs=0;
      for(int b=0;b<n;b++){
        if(take[b]){mask_obs|=1;profile_count[16+bank[b].op]++;}
        if(bank[b].live && !blocked[b] && !ready[b]){mask_obs|=2;profile_count[19]++;}
        if(ready[b] && !take[b])mask_obs|=4;
        if(blocked[b])mask_obs|=8;
      }
      ++profile_count[mask_obs];''')
p.write_text(s)
PY
g++ -std=c++20 -O3 -g0 -DSPDLOG_COMPILED_LIB -I"$R/src" -I"$R/ext/yaml-cpp/include" -I"$R/ext/spdlog/include" -I"$R/ext/argparse/include" -I"$Y" -fPIC -shared "$PP/binding.cpp" -o "$PP/libdie.so" -L"$R" -Wl,-rpath,"$R" -lramulator

