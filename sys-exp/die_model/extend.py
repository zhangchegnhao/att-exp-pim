"""Patch only the independent 1A controller copy. PU and IDRAM sources stay intact."""
import os
from pathlib import Path
root=Path(os.environ['S'])/'hbm_domain'
dst=Path(os.environ['T'])/'ext'
dst.mkdir(exist_ok=True)
s=(root/'domain.hpp').read_text()
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change('Time portfree','''int limitB[3]{},split=0,ii=0,setup=0,turn=0,phase_offset=0,spacing=0;
    Time column[16]{},nextLocal[1024]{},bg[256]{};
    int direction[1024]{};
    Time portfree''')
change('auto& ct=c[a>>30];','''if ((a & 0xffffff)+32>limitB[port])return -1;
        auto& ct=c[a>>30];''')
change('assert(t>=ct.ca','''bool col=split&&(op==rd||op==write);
        auto& bus=col?column[h]:ct.ca;
        assert(t>=bus''')
change('ct.ca=t+', 'bus=t+')
change('stats.ca+=ct.ca-t;', 'stats.ca+=bus-t;')
change('log(h,"CA",string(m->m_commands(op)).c_str(),id,b,ct.ca);','log(h,col?"COLUMN":"CA",string(m->m_commands(op)).c_str(),id,b,bus);')
change('if(t<ct.ca){wait("CA",ct.ca);continue;}', '''auto until=split&&op==target?column[h]:ct.ca;
                if(t<until){wait("CA",until);continue;}''')
change('if(free>t){wait("LOCAL",free);continue;}', '''int dir=r.wr?2:1;
                Time until=max({free+((direction[key]&&direction[key]!=dir)?turn*ck:0),nextLocal[b],bg[b/4]});
                if(until>t){wait("LOCAL",until);continue;}
                direction[key]=dir;nextLocal[b]=t+ii*ck;bg[b/4]=t+spacing*ck;''')
change('r.start=(t+period','r.start=(t+setup*ck+period')
change('if(refresh){','if(phase_offset?(tick+(h*refi/16))%refi==0:refresh){')
change('Device* device(const char*)','''void limits(int* p){
    assert(!uni->seq);
    for(int i=0;i<3;++i){assert(p[i]>0&&p[i]<=1<<24&&p[i]%1024==0);uni->limitB[i]=p[i];}
    uni->split=p[3];uni->ii=p[4];uni->setup=p[5];uni->turn=p[6];uni->phase_offset=p[7];uni->spacing=p[8];
    uni->exp_limit=p[9];uni->attB=p[10];
    assert((p[9]==1||p[9]==2||p[9]==4)&&(p[10]==8||p[10]==16));
}
Device* device(const char*)''')
(dst/'domain.hpp').write_text(s)
b=(root/'build.sh').read_text().replace('source "$(dirname "$0")/env.sh"','source "$S/hbm_domain/env.sh" "$1" "$2"').replace('-I"$Y"','-I"$T/ext" -I"$Y"')
(dst/'build.sh').write_text(b)

with (dst/'domain.hpp').open('a') as f:f.write(r"""
// Deterministic streaming test source. One input queue per active channel.
extern "C" long long stream_probe(int p,int n,int reps,Time* bases){
    int wi[8]{},seen[128]{},returned=0;
    int width=min(n,16),chans=n/width;Time last=0;
    vector<int> active;
    while(returned<n*reps){
        for(int h=0;h<chans;h++){
            for(;wi[h]<width*reps;++wi[h]){
                int ix=h*width+wi[h]%width;
                int id=uni->add(p,bases[ix]+32*(wi[h]/width),false,uni->now,ix,32);
                assert(id>=0);
                if(!id)break;
                active.push_back(id);
            }
        }
        uni->advance(uni->now+uni->ck);
        int kept=0;
        for(int id:active){
            Reply r;
            if(!uni->take(id,r)){active[kept++]=id;continue;}
            assert(r.bank==bases[r.tag]>>24 && r.end<=uni->now);
            seen[r.tag]++;last=max(last,r.end);returned++;
        }
        active.resize(kept);
        assert(uni->tick<10000000);
    }
    for(int i=0;i<n;i++)assert(seen[i]==reps);
    assert(active.empty()&&uni->callbacks.empty());return last;
}
""")

