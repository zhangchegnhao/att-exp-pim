// Single process per simulation. Use the real memory system's clock even
// when its controller calls the plugin twice in a tick.
#include "base/base.h"
#include "memory_system/memory_system.h"
#include "dram_controller/controller.h"
#include "dram_controller/plugin.h"
#include <iostream>
#include <map>
using namespace Ramulator;
using namespace std;
static long long cycle;
static IDRAM* device_;
static multimap<long long,int> bursts;
namespace Ramulator {
class Observe final: public IControllerPlugin, public Implementation {
 RAMULATOR_REGISTER_IMPLEMENTATION(IControllerPlugin,Observe,"Observe","Read-only issue tap");
 public:
 void init() override {}
 void setup(IFrontEnd*,IMemorySystem*) override {}
 void update(bool valid, ReqBuffer::iterator& it) override {
    if (!valid) return;
    auto cmd=device_->m_commands(it->command);
    cout<<"C "<<cycle<<" "<<it->source_id<<" "<<cmd;
    for(int i:it->addr_vec) cout<<" "<<i;
    cout<<"\n";
    if(cmd=="WR") bursts.emplace(cycle+device_->m_timing_vals("nCWL")+device_->m_timing_vals("nBL"),it->source_id);
 }
};
}
int main(int argc,char**argv){
 auto cfg=YAML::LoadFile(argv[1]);
 cfg["MemorySystem"]["Controller"]["plugins"]=YAML::Load("[{ControllerPlugin: {impl: Observe}}]");
 auto mem=Factory::create_memory_system(cfg);
 mem->connect_frontend(nullptr);
 device_=mem->get_ifce<IDRAM>();
 cout<<"K "<<device_->m_timing_vals("tCK_ps")<<" "<<device_->m_timing_vals("nREFI")<<" "<<device_->m_read_latency<<"\n";
 char op;
 while(cin>>op){
   if(op=='S'){
     int id,wr; long long a;
     cin>>id>>a>>wr;
     Request r(a,wr,id,[](Request& q){cout<<"R "<<cycle<<" "<<q.source_id<<" "<<q.depart<<"\n";});
     bool ok=mem->send(r);
     cout<<"S "<<cycle<<" "<<id<<" "<<ok<<"\n";
   }else if(op=='T'){
     int n; cin>>n;
     while(n--){
       ++cycle;mem->tick();
       while(!bursts.empty() && bursts.begin()->first<=cycle){
         cout<<"W "<<cycle<<" "<<bursts.begin()->second<<"\n";
         bursts.erase(bursts.begin());
       }
     }
     cout<<"T "<<cycle<<"\n";
   }else return 1;
 }
}
