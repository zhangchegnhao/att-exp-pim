#include <unordered_map>
// Derived from the V3 stream. Up to 16 physical banks in one rank.
// Integer time. Python grants one dot after reserving the destination.
// The stream returns immediately at the first completed dot or host event.
struct Fragment {
  int id,offset,n,used=0;
  Time generated,accepted,issue=-1,due=-1;
  bool arrived=false; int disposition=0,sent=0;
  AddrVec_t addr;
  int task=-1,token=-1,expert=-1,ecg=-1;
};
struct TaskTag { int task,token,expert,ecg; };

struct Lane {
  int op,tile,row,col,dot,base,length,pos,next,active,filled,serial=0;
  int task=-1,token=-1,expert=-1,ecg=-1;
  int pending=0,inflight=0,first=-1,last=0;
  bool live=false;
  Time since=-1,last_return=-1;
  deque<Fragment> fifo;
};
enum Stat {ACCEPT,ISSUE,RETURN,WORK,WEIGHT,INPUT,ZWAIT,QUEUE,FULL,CREDIT,
  PEAK,ALLOC,OUT,WAIT,ACT,PRE,HIT,MISS,CONFLICT,REF,FREEZE,MUX,BUS,
  PAYLOAD,LOGICAL,IBUS,IPEAK,CHUNK,BARRIER,DENIED,DOWN,OOO,GAP,PAIRS,
  FIRSTRET,LASTRET,BUSY,PARTIAL,MAXGAP,DRAMRETURN,FIRSTISSUE,LASTISSUE,STREAM,STREAMWALL,LOCALWAIT,CONTEND,MAXBANKS,PHY,PRESERVED,INLIMIT,STREAMPEAK,BANKACTIVE,COMMANDWAIT,NSTATS};
struct Stream {
  // Optional observation only. Per PU window, per physical bank; slot 16 = command bus.
  enum Item {MAC, SUPPLY, FIFO, XREAD, ZREAD, STARVED, DENIED_BG, COMMAND, DRAM_RD, ITEMS};
  using Bin = array<array<Time,ITEMS>,17>;
  vector<Bin> bins;
  unordered_map<int,TaskTag> tags;
  int span=0;
  int max_trace_rows=50000;
  int trace_rows[6]{};
  Bin* win=nullptr;
  void observe(int width, const char* path){
    span=width;
    if(*path){
      string root(path);
      cmd=fopen((root+"/dram_command_trace.csv").c_str(),"w");assert(cmd);
      fprintf(cmd,"dram_cycle,global_time_ps,command,request_id,task_id,token_id,expert_id,ecg_id,physical_bank_id,bg,ba,row,column,rank,pseudo_channel\n");
      auto open=[&](string name,const char* header){
        auto f=fopen((root+"/"+name+"_trace.csv").c_str(),"w");
        assert(f);fprintf(f,"%s\n",header);return f;
      };
      local=open("local_weight_transfer","pu_cycle,physical_bank,request_id,task_id,token_id,expert_id,ecg_id,row,byte_offset,bytes,activated_ready_ps");
      req=open("weight_request","request_id,task_id,token_id,expert_id,ecg_id,physical_bank_id,local_bank,matrix_type,tile_id,dot_id,global_row,column_start,column_count,physical_address,earliest_issue_ps,accepted_ps");
      ret=open("weight_completion","request_id,task_id,token_id,expert_id,ecg_id,physical_bank_id,command_issue_ps,completion_ps,fifo_pu_cycle,returned_bytes,status");
      beats=open("mac_beat","pu_cycle,physical_bank_id,request_id,task_id,token_id,expert_id,ecg_id,global_column,elements,operation,global_row");
      buf=open("weight_fifo","pu_cycle,physical_bank_id,task_id,token_id,expert_id,ecg_id,reserved_bytes,available_bytes,allocated_bytes,outstanding,stall");
    }
  }
  vector<Lane> bank;
  vector<int> physical,opened,rrLocal;
  vector<Time> readyAt,hold;
  vector<Time> payload,bankActive;
  int speed,gran,startup,maxActive,aggregate,privateWidth,rcd;
  FILE* local=nullptr;
  void supply(Time now);
  int n,pu,dc,lanes,slots,limit,cap,latency,ports,reorder,input,bw,chunk,zwidth,sync,share,refresh;
  int cycle=0,dt=0,rr=0,ir=0,seq=0,allowed=0;
  Time stat[NSTATS]{};
  Device* dev;
  int expected_reads; 
  int rd,act,pre,ref,refi,rfc,rp,bl,phase=0,resume=0,lastpre=-1000;

  FILE *cmd=nullptr,*req=nullptr,*ret=nullptr,*beats=nullptr,*buf=nullptr;
  Stream(Device*d,const int*k,const char* root):dev(d){
    n=k[0];pu=k[1];dc=k[2];lanes=k[3];slots=k[4];limit=k[5];cap=k[6];latency=k[7];
    ports=k[8];reorder=k[9];input=k[10];bw=k[11]/2;chunk=k[12]/2;zwidth=k[13]/2;
    sync=k[14];share=k[15];refresh=k[16];expected_reads=k[17];
    bank.resize(n);physical.assign(k+24,k+24+n);opened.assign(n,-1);
    readyAt.resize(n);hold.resize(n);payload.resize(n);bankActive.resize(n);rrLocal.resize(4);
    speed=k[18];gran=k[19];startup=k[20];maxActive=k[21];aggregate=k[22];privateWidth=k[23]/2;
    if(dev){
      auto m=dev->dram;
      rcd=m->m_timing_vals("nRCDRD");
      rd=m->m_commands("RD");act=m->m_commands("ACT");pre=m->m_commands("PRE");ref=m->m_commands("REFab");
      refi=m->m_timing_vals("nREFI");rfc=m->m_timing_vals("nRFC");rp=m->m_timing_vals("nRP");bl=m->m_timing_vals("nBL");
    }
    if(root && *root){
      auto open=[&](string name,const char* header){
        auto f=fopen((string(root)+"/"+name+"_trace.csv").c_str(),"w");
        assert(f);fprintf(f,"%s\n",header);return f;
      };
      local=open("local_weight_transfer","pu_cycle,physical_bank,request_id,task_id,token_id,expert_id,ecg_id,row,byte_offset,bytes,activated_ready_ps");
      cmd=open("dram_command","dram_cycle,global_time_ps,command,request_id,task_id,token_id,expert_id,ecg_id,physical_bank_id,bg,ba,row,column,rank,pseudo_channel");
      req=open("weight_request","request_id,task_id,token_id,expert_id,ecg_id,physical_bank_id,local_bank,matrix_type,tile_id,dot_id,global_row,column_start,column_count,physical_address,earliest_issue_ps,accepted_ps");
      ret=open("weight_completion","request_id,task_id,token_id,expert_id,ecg_id,physical_bank_id,command_issue_ps,completion_ps,fifo_pu_cycle,returned_bytes,status");
      beats=open("mac_beat","pu_cycle,physical_bank_id,request_id,task_id,token_id,expert_id,ecg_id,global_column,elements,operation,global_row");
      buf=open("weight_fifo","pu_cycle,physical_bank_id,task_id,token_id,expert_id,ecg_id,reserved_bytes,available_bytes,allocated_bytes,outstanding,stall");
    }
  }
  ~Stream(){for(auto f:{cmd,req,ret,beats,buf,local})if(f)fclose(f);}
  void start(int b,int op,int tile,int dot,int row,int col,int length,int addr,
             int task=-1,int token=-1,int expert=-1,int ecg=-1){
    auto& x=bank[b];assert(!x.live&&x.fifo.empty()&&addr%gran==0);
    x.op=op;x.tile=tile;x.dot=dot;x.row=row;x.col=col;x.length=length;x.base=addr;
    x.task=task;x.token=token;x.expert=expert;x.ecg=ecg;
    x.pos=x.next=x.active=x.filled=0;x.live=true;x.first=-1;x.since=-1;
    if(op!=2)x.serial++;
  }
  void generate(int b){
    auto& x=bank[b];
    while(x.next<x.length){
      if(x.since<0)x.since=Time(cycle)*pu;
      if(x.pending>=cap){stat[QUEUE]++;break;}
      if(int(x.fifo.size())>=slots){stat[FULL]++;break;}
      if(x.inflight>=limit){stat[CREDIT]++;break;}
      int a=x.base+2*x.next;
      Fragment f{++seq,x.next,min(gran/2,x.length-x.next),0,x.since,Time(cycle)*pu};
      f.task=x.task;f.token=x.token;f.expert=x.expert;f.ecg=x.ecg;
      if(cmd)tags[f.id]=TaskTag{x.task,x.token,x.expert,x.ecg};
      if(dev){
        f.addr=dev->decode(a);
        assert(4*f.addr[3]+f.addr[4]==physical[b] && f.addr[0]+f.addr[1]+f.addr[2]==0 && (a%1024)+gran<=1024);
      }
      if(req && trace_rows[0]++<max_trace_rows)fprintf(req,"%d,%d,%d,%d,%d,%d,%d,%s,%d,%d,%d,%d,%d,%d,%lld,%lld\n",
        f.id,f.task,f.token,f.expert,f.ecg,physical[b],b,
        x.op==0?"Gate":x.op==1?"Up":"Down",x.tile,x.dot,x.row,x.col+f.offset,f.n,a,f.generated,f.accepted);
      x.next+=f.n;x.since=-1;x.fifo.push_back(move(f));x.pending++;x.inflight++;
      stat[ACCEPT]++;stat[ALLOC]=max(stat[ALLOC],Time(x.fifo.size()*gran));
      stat[PRESERVED]=max(stat[PRESERVED],Time(x.inflight*gran));stat[OUT]=max(stat[OUT],Time(x.inflight));
    }
  }
  void issue(int b,Fragment& f,Time t,Time delay){
    assert(f.issue<0&&t>=f.accepted);
    f.issue=t;f.due=t+delay;bank[b].pending--;
    if(!stat[ISSUE])stat[FIRSTISSUE]=t;stat[LASTISSUE]=t;
    stat[ISSUE]++;stat[WAIT]+=t-f.accepted;
  }
  void fixed(int b){
    int left=ports;
    for(auto& f:bank[b].fifo)if(f.issue<0 && left>0){
      left--;
      issue(b,f,Time(cycle)*pu,Time(latency+(reorder && f.offset==0?3:0))*dc);
      if(cmd)fprintf(cmd,"%lld,%lld,FIX,%d,%d,-1,-1,0\n",f.issue/dc,f.issue,f.id,b);
    }
  }
  void memory(Time now);
  int arrive(int b,Time now){
    auto& x=bank[b];
    int available=0,bytes=0;
    bool hole=false;
    for(auto& f:x.fifo){
      if(!f.arrived && f.due>=0 && f.due<=now){
        assert(f.issue>=0 && x.inflight>0);
        stat[DRAMRETURN]=max(stat[DRAMRETURN],f.due);
        f.arrived=true;x.inflight--;stat[RETURN]++;
        if(hole)stat[OOO]++;
        if(ret && trace_rows[1]++<max_trace_rows)fprintf(ret,"%d,%d,%d,%d,%d,%d,%lld,%lld,%d,%d,OK\n",
          f.id,f.task,f.token,f.expert,f.ecg,physical[b],f.issue,f.due,cycle,gran);
        if(cmd)tags.erase(f.id);
        if(x.last_return>=0){
          stat[GAP]+=now-x.last_return;stat[PAIRS]++;
          stat[MAXGAP]=max(stat[MAXGAP],now-x.last_return);
        }
        x.last_return=now;
        if(stat[RETURN]==1)stat[FIRSTRET]=now;
        stat[LASTRET]=now;
      }
      if(!f.arrived)hole=true;
      else{
        bytes+=2*(f.n-f.used);
        if(!hole)available+=f.n-f.used;
      }
    }
    stat[PEAK]=max(stat[PEAK],Time(bytes));
    if(buf && trace_rows[2]++<max_trace_rows)fprintf(buf,"%d,%d,%d,%d,%d,%d,%d,%d,%zu,%d,%d\n",cycle,physical[b],x.task,x.token,
      x.expert,x.ecg,gran*x.inflight,bytes,gran*x.fifo.size(),x.inflight,!available);
    return min(lanes,available);
  }
  // I2 broadcasts equal spans. I3 writes the local chunk at the end of the cycle.
  void operands(int* take,bool* blocked){
    int off[16]{},need[16]{},left=bw;
    for(int b=0;b<n;b++){
      auto& x=bank[b];
      if(!x.live||blocked[b])continue;
      if(x.op==2){
        if(take[b]>zwidth)stat[ZWAIT]++;
        take[b]=min(take[b],zwidth);
        if(take[b])stat[DOWN]++;
      }else if(input==0){
        if(take[b]>privateWidth)stat[INLIMIT]++;
        take[b]=min(take[b],privateWidth);
      }else if(input==2){
        if(take[b]>bw)stat[INLIMIT]++;
        off[b]=x.pos;need[b]=min(take[b],bw);take[b]=0;
      }else if(input==3){
        take[b]=min(take[b],x.filled-x.pos);
        off[b]=x.filled;
        need[b]=min({chunk-(x.filled-x.pos-take[b]),bw,x.length-x.filled});
      }
    }
    int next=ir;
    for(int j=0;j<n;j++){
      int b=(ir+j)%n,size=need[b];
      if(!size || size>left)continue;
      left-=size;next=(b+1)%n;
      for(int k=0;k<n;k++)if(need[k]==size&&off[k]==off[b]){
        stat[LOGICAL]+=2*size;need[k]=0;
        if(input==2)take[k]=size;
        else {
          auto& x=bank[k];x.filled+=size;
          stat[CHUNK]=max(stat[CHUNK],2LL*(x.filled-x.pos-take[k]));
          assert(x.filled-x.pos-take[k]<=chunk);
        }
      }
    }
    ir=next;
    if(left<bw){stat[IBUS]++;stat[PAYLOAD]+=2*(bw-left);stat[IPEAK]=max(stat[IPEAK],2LL*(bw-left));}
    for(int b=0;b<n;b++)if(need[b])stat[DENIED]++;
  }
  bool consume(int b,int count){
    auto& x=bank[b];assert(count<=lanes);
    if(x.first<0)x.first=cycle;
    x.active++;stat[BUSY]++;stat[WORK]+=count;
    if(count<lanes)stat[PARTIAL]++;
    while(count){
      auto& f=x.fifo.front();
      assert(f.arrived&&f.offset+f.used==x.pos);
      int k=min(count,f.n-f.used);
      if(beats && trace_rows[3]++<max_trace_rows)fprintf(beats,"%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%d\n",cycle,physical[b],f.id,
        f.task,f.token,f.expert,f.ecg,x.col+x.pos,k,x.op==0?"Gate":x.op==1?"Up":"Down",x.row);
      x.pos+=k;f.used+=k;count-=k;
      if(f.used==f.n)x.fifo.pop_front();
    }
    if(x.pos!=x.length)return false;
    assert(x.fifo.empty()&&!x.inflight&&!x.pending);
    x.live=false;x.last=cycle+1;
    return true;
  }
  int advance(int stop,int* out){
    int mask=0;
    while(cycle<stop&&!mask){
      Time now=Time(cycle)*pu;
      if(span && cycle%span==0){
        bins.emplace_back(Bin{});
        win=&bins.back();
      }
      memory(now);
      bool all=true,blocked[16]{};
      int take[16]{},ready[16]{};
      for(int b=0;b<n;b++)all&=bank[b].live&&bank[b].op!=2&&bank[b].serial==allowed+1;
      if(sync&&all)allowed++;
      for(int b=0;b<n;b++){
        auto& x=bank[b];if(!x.live)continue;
        if(sync&&x.op!=2&&x.serial>allowed){blocked[b]=true;stat[BARRIER]++;continue;}
        generate(b);
        }
      if(speed)supply(now);
      for(int b=0;b<n;b++){
        if(!bank[b].live||blocked[b])continue;
        ready[b]=take[b]=arrive(b,now);
        if(!take[b])stat[WEIGHT]++;
      }
      operands(take,blocked);
      for(int b=0;b<n;b++){
        if(ready[b]&&!take[b])stat[INPUT]++;
        if(win && bank[b].live){
          auto& r=(*win)[physical[b]];
          r[FIFO]+=bank[b].fifo.size();
          if(take[b]){r[MAC]++;r[bank[b].op==2?ZREAD:XREAD]++;}
          if(!ready[b])r[STARVED]++;
        }
        if(take[b]&&consume(b,take[b])){
          mask|=1<<b;out[1+2*b]=bank[b].first;out[2+2*b]=bank[b].active;
        }
      }
      cycle++;
    }
    out[0]=cycle;return mask;
  }
};
extern "C" {
void observe_stream(Stream*s,int width,const char* path){s->observe(width,path);}
int read_windows(Stream*s,Time* dest){
  if(dest)for(auto& w:s->bins)for(auto& a:w)dest=copy(a.begin(),a.end(),dest);
  return s->bins.size();
}
Stream* stream_create(Device*d,const int*k,const char* root){return new Stream(d,k,root);}
void stream_start(Stream*s,int b,int op,int tile,int dot,int row,int col,int length,int addr){s->start(b,op,tile,dot,row,col,length,addr);}
void stream_start_tagged(Stream*s,int b,int op,int tile,int dot,int row,int col,int length,int addr,
                         int task,int token,int expert,int ecg){
  s->start(b,op,tile,dot,row,col,length,addr,task,token,expert,ecg);
}
int stream_advance(Stream*s,int stop,int* out){return s->advance(stop,out);}
void bank_stats(Stream*s,Time* out){copy_n(s->payload.begin(),s->n,out);copy_n(s->bankActive.begin(),s->n,out+s->n);}
void stream_stats(Stream*s,Time* out){copy_n(s->stat,NSTATS,out);}
void stream_close(Stream*s){delete s;}
}
