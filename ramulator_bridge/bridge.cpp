#include "base/base.h"
#include "dram/dram.h"
#include "memory_system/memory_system.h"
#include "addr_mapper/addr_mapper.h"
#include <cassert>
#include <cstdio>
#include <deque>
#include <algorithm>
using namespace Ramulator;
using namespace std;
using Time = long long;
struct Device {
  IDRAM *dram;
  IAddrMapper *map;
  Device(const char *file){
    auto config=YAML::LoadFile(file);
    config["MemorySystem"]["Controller"].remove("plugins");
    auto mem=Factory::create_memory_system(config);
    mem->connect_frontend(nullptr);
    dram=mem->get_ifce<IDRAM>();
    map=mem->get_ifce<IAddrMapper>();
    assert(dram->m_organization.count==vector<int>({16,2,2,4,4,16384,32}));
    assert(dram->m_internal_prefetch_size*dram->m_channel_width==256);
  }
  AddrVec_t decode(Time address){
    Request req(address,0);
    map->apply(req);
    return move(req.addr_vec);
  }
};
extern "C" {
Device* device(const char* file){return new Device(file);}
int timing(Device*d,const char* key){return d->dram->m_timing_vals(key);}
void decode_many(Device*d,int n,const Time* addresses,int* dest){
  for(int i=0;i<n;i++){
    auto a=d->decode(addresses[i]);
    dest=copy(a.begin(),a.end(),dest);
  }
}
// Microbenchmark: independent bank heads, one channel issue slot, open page.
void micro(Device*d,int n,int banks,const char* path){
  auto m=d->dram;
  int rd=m->m_commands("RD");
  FILE* f=fopen(path,"w");
  vector<int> pos(banks);
  int rr=0;
  for(int t=1,left=n*banks;left;t++){
    m->tick();
    for(int j=0;j<banks;j++){
      int b=(j+rr)%banks;
      if(pos[b]==n) continue;
      auto a=d->decode((b<<24)+32*pos[b]);
      int cmd=m->get_preq_command(rd,a);
      if(!m->check_ready(cmd,a)) continue;
      m->issue_command(cmd,a);
      fprintf(f,"%d,%s,0,0,0,0,%d,%d,%d\n",t,string(m->m_commands(cmd)).c_str(),b,a[5],a[6]);
      if(cmd==rd){pos[b]++;left--;}
      rr=(b+1)%banks;
      break;
    }
  }
  fclose(f);
}
}
#include "stream.h"
// One command slot per channel. A maintenance epoch drains open banks with
// individual PREs (so nRAS and nRTPL are enforced even for a channel REF).
void Stream::memory(Time now){
  if(!dev)return;
  auto m=dev->dram;
  while(Time(dt+1)*dc<=now){
    dt++;m->tick();
    Time t=Time(dt)*dc;
    auto send=[&](int c,const AddrVec_t& a,int id){
      assert(m->check_ready(c,a));
      m->issue_command(c,a);
      if(cmd)fprintf(cmd,"%d,%lld,%s,%d,%d,%d,%d,%d\n",dt,t,string(m->m_commands(c)).c_str(),id,a[4],a[5],a[6],a[1]);
    };
    if(refresh && dt%refi==0 && stat[ISSUE]<expected_reads)phase=1;
    if(phase || dt<resume){
      stat[FREEZE]++;
      if(!phase)continue;
      int b=0;
      while(b<n && opened[b]<0)b++;
      if(b<n){
        AddrVec_t a{0,0,0,0,b,opened[b],0};
        if(m->check_ready(pre,a)){
          send(pre,a,-1);stat[PRE]++;opened[b]=-1;lastpre=dt;
        }
      }else if(dt-lastpre>=rp){
        AddrVec_t a{0,phase-1,-1,-1,-1,-1,-1};
        if(m->get_preq_command(ref,a)==ref && m->check_ready(ref,a)){
          send(ref,a,-1);stat[REF]++;
          if(++phase==3){phase=0;resume=dt+rfc;}
        }
      }
      continue;
    }
    for(int j=0;j<n;j++){
      int b=(rr+j)%n;
      auto& x=bank[b];
      if(!x.pending)continue;
      auto& f=*find_if(x.fifo.begin(),x.fifo.end(),[](const Fragment& f){return f.issue<0;});
      if(f.accepted>=t)continue;
      auto& a=f.addr;
      int c=m->get_preq_command(rd,a);
      if(!m->check_ready(c,a))continue;
      if(c==rd && share && from[b]<=t && t<until[b]){stat[MUX]++;continue;}
      send(c,a,f.id);
      if(c==act){
        assert(opened[b]<0);
        opened[b]=a[5];stat[ACT]++;if(!f.disposition)f.disposition=1;
      }else if(c==pre){
        assert(opened[b]>=0 && opened[b]!=a[5]);
        opened[b]=-1;lastpre=dt;stat[PRE]++;f.disposition=2;
      }else{
        assert(c==rd && opened[b]==a[5]);
        stat[HIT+f.disposition]++;issue(b,f,t,dc*m->m_read_latency);stat[BUS]+=bl;
      }
      rr=(b+1)%n;
      break;
    }
  }
}
