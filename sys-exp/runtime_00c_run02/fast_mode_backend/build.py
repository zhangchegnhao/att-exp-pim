import os
from pathlib import Path
p=Path(os.environ['PP'])
s=(Path(os.environ['T'])/'ext/domain.hpp').read_text()
def patch(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
patch('Ctrl c[16];','Ctrl c[16]; unsigned awake=0;')
patch('ct.q.push_back','awake |= 1u<<(a>>30); ct.q.push_back')
patch('for(int h=0;h<16;h++){\n                auto& ct=c[h];','''if(refresh || phase_offset) awake=65535;
            for(unsigned bits=awake;bits;bits&=bits-1){
                int h=__builtin_ctz(bits);
                auto& ct=c[h];''')
patch('else if(!ct.q.empty())run(h,ct,t);','''else if(!ct.q.empty())run(h,ct,t);
                if(!ct.phase && t>=ct.resume && ct.q.empty()) awake &= ~(1u<<h);''')
(p/'domain.hpp').write_text(s)
with (p/'binding.cpp').open('a') as f:f.write((Path(__file__).parent/'batch.inc').read_text())
