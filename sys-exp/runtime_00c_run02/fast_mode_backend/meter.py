# Instrumented clone of baseline controller, excluded from speedup measurements.
import os
from pathlib import Path
p=Path(os.environ['PP'])
s=(Path(os.environ['T'])/'ext/domain.hpp').read_text()
s='''#include <chrono>
static Time ns[10]{};
struct Meter {
 int k;
 std::chrono::steady_clock::time_point begin;
 Meter(int i):k(i),begin(std::chrono::steady_clock::now()){}
 ~Meter(){ns[k]+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin).count();ns[k+5]++;}
};
extern "C" void read_profile(Time* dest){memcpy(dest,ns,sizeof(ns));}
'''+s
for i,name in enumerate(['int add(', 'void complete(', 'bool take(', 'void advance(', 'void run(']):
 assert s.count(name)==1
 at=s.index('{',s.index(name))+1
 s=s[:at]+f'Meter measure({i});'+s[at:]
(p/'domain.hpp').write_text(s)
