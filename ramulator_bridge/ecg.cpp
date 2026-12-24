#include <array>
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
#include "ecg_stream.h"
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
      if(win){
        // dt is processed at ceil(dt*dc/pu), bin by its actual issue time.
        auto& w=bins[t/(pu*Time(span))];
        w[16][COMMAND]++;
        if(c==rd)w[a[3]*4+a[4]][DRAM_RD]++;
      }
      if(cmd && trace_rows[5]++<max_trace_rows){
        auto it=tags.find(id);
        TaskTag tag=it==tags.end()?TaskTag{-1,-1,-1,-1}:it->second;
        int physical_id=(a[3]>=0 && a[4]>=0)?a[3]*4+a[4]:-1;
        fprintf(cmd,"%d,%lld,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
          dt,t,string(m->m_commands(c)).c_str(),id,tag.task,tag.token,tag.expert,tag.ecg,
          physical_id,a[3],a[4],a[5],a[6],a[2],a[1]);
      }
    };
    if(refresh && dt%refi==0 && stat[ISSUE]<expected_reads)phase=1;
    if(phase || dt<resume){
      stat[FREEZE]++;
      if(!phase)continue;
      int b=0;
      while(b<n && opened[b]<0)b++;
      if(b<n){
        AddrVec_t a{0,0,0,physical[b]/4,physical[b]%4,opened[b],0};
        if(t>=hold[b] && m->check_ready(pre,a)){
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
      if(speed && c==rd)continue;
      if(!m->check_ready(c,a) || (c==pre && t<hold[b])){stat[COMMANDWAIT]++;continue;}
      send(c,a,f.id);
      if(c==act){
        assert(opened[b]<0);
        opened[b]=a[5];readyAt[b]=t+rcd*dc+Time(startup)*pu;stat[ACT]++;if(!f.disposition)f.disposition=1;
      }else if(c==pre){
        assert(opened[b]>=0 && opened[b]!=a[5]);
        opened[b]=-1;lastpre=dt;stat[PRE]++;f.disposition=2;
      }else{
        assert(c==rd && opened[b]==a[5]);
        payload[b]+=32;stat[PHY]+=32;stat[HIT+f.disposition]++;issue(b,f,t,dc*m->m_read_latency);stat[BUS]+=bl;
      }
      rr=(b+1)%n;
      break;
    }
  }
}

// A sub-beat occupies [now, now+pu). A partly filled FIFO slot survives
// maintenance. Each subsequent sub-beat must revalidate the row and tRCD.
void Stream::supply(Time now){
  if(phase || dt<resume)return;
  int simultaneous=0,total=0;
  bool candidate[16]{};
  for(int b=0;b<n;b++){
    auto& x=bank[b];
    if(opened[b]>=0)stat[BANKACTIVE]++;
    if(!x.pending)continue;
    auto& f=*find_if(x.fifo.begin(),x.fifo.end(),[](auto& f){return f.issue<0;});
    if(opened[b]!=f.addr[5] || now<readyAt[b]){stat[LOCALWAIT]++;continue;}
    candidate[b]=true;
  }
  for(int g=0;g<4;g++){
    int budget=aggregate,grants=0,next=rrLocal[g];
    for(int j=0;j<n;j++){
      int b=(rrLocal[g]+j)%n;
      if(!candidate[b]||physical[b]/4!=g)continue;
      if(!budget||grants==maxActive){stat[CONTEND]++;if(win)(*win)[physical[b]][DENIED_BG]++;continue;}
      int left=min(speed,budget),used=0;
      auto& x=bank[b];
      for(auto& f:x.fifo){
        if(f.issue>=0)continue;
        if(!left||f.addr[5]!=opened[b])break;
        assert(now>=readyAt[b] && dev->dram->get_preq_command(rd,f.addr)==rd);
        int bytes=min(left,gran-f.sent);
        int off=(x.base+2*f.offset)%1024+f.sent;
        assert(off+bytes<=1024 && bytes>0);
        if(local && trace_rows[4]++<max_trace_rows)fprintf(local,"%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld\n",
          cycle,physical[b],f.id,f.task,f.token,f.expert,f.ecg,opened[b],off,bytes,readyAt[b]);
        f.sent+=bytes;used+=bytes;left-=bytes;hold[b]=now+pu;
        if(f.sent==gran){
          stat[HIT+f.disposition]++;
          issue(b,f,now,pu);
        }
      }
      assert(used>0 && used<=speed);
      if(win)(*win)[physical[b]][SUPPLY]++;
      payload[b]+=used;bankActive[b]++;stat[PHY]+=used;
      total+=used;budget-=used;grants++;next=(b+1)%n;
    }
    assert(budget>=0 && grants<=maxActive);
    simultaneous+=grants;rrLocal[g]=next;
  }
  stat[STREAM]+=simultaneous;
  stat[STREAMWALL]+=simultaneous>0;
  stat[MAXBANKS]=max(stat[MAXBANKS],Time(simultaneous));
  stat[STREAMPEAK]=max(stat[STREAMPEAK],Time(total));
}
