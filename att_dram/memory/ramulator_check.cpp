// Read-only consumer of the existing AttAcc IDRAM. No frontend or trace plugins.
#include "base/base.h"
#include "dram/dram.h"
#include "memory_system/memory_system.h"
#include "addr_mapper/addr_mapper.h"
#include <iostream>
#include <fstream>
using namespace Ramulator;
int main(int argc,char** argv){
  auto cfg=YAML::LoadFile(argv[1]);
  cfg["MemorySystem"]["Controller"].remove("plugins");
  auto sys=Factory::create_memory_system(cfg);
  sys->connect_frontend(nullptr);
  auto d=sys->get_ifce<IDRAM>();
  auto mapper=sys->get_ifce<IAddrMapper>();
  for(auto key:{"tCK_ps","nBL","nCL","nCWL","nRCDRD","nRCDWR","nRP","nRAS","nRC","nRTPL","nWR","nRRDS","nRRDL","nFAW","nCCDS","nCCDL","nWTRS","nWTRL","nREFI","nRFC"})
    std::cout<<key<<" "<<d->m_timing_vals(key)<<"\n";
  std::cout<<"org";
  for(int n:d->m_organization.count) std::cout<<" "<<n;
  std::cout<<" "<<d->m_internal_prefetch_size<<" "<<d->m_channel_width<<"\n";
  if(argc<3) return 0;
  std::ifstream in(argv[2]);
  long long when,addr,clock=0;
  std::string op;
  int n=0;
  while(in>>when>>op>>addr){
    Request r(addr,0);
    mapper->apply(r);
    auto a=r.addr_vec;
    if(op=="REFab") a={0,0,-1,-1,-1,-1,-1};
    int cmd=d->m_commands(op);
    while(clock<when){clock++;d->tick();}
    if(clock!=when || !d->check_ready(cmd,a) ||
      ((op=="RD"||op=="WR"||op=="REFab") && d->get_preq_command(cmd,a)!=cmd)){
      std::cerr<<"Rejected command "<<n<<" "<<when<<" "<<op<<" "<<addr<<"\n";
      return 2;
    }
    d->issue_command(cmd,a);
    ++n;
  }
  std::cout<<"accepted "<<n<<"\n";
}
