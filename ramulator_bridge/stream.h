// Integer time. Python grants one dot after reserving the destination.
// The stream returns immediately at the first completed dot or host event.
struct Fragment {
  int id,offset,n,used=0;
  Time generated,accepted,issue=-1,due=-1;
  bool arrived=false; int disposition=0;
  AddrVec_t addr;
};
struct Lane {
  int op,tile,row,col,dot,base,length,pos,next,active,filled,serial=0;
  int pending=0,inflight=0,first=-1,last=0;
  bool live=false;
  Time since=-1,last_return=-1;
  deque<Fragment> fifo;
};
enum Stat {ACCEPT,ISSUE,RETURN,WORK,WEIGHT,INPUT,ZWAIT,QUEUE,FULL,CREDIT,
  PEAK,ALLOC,OUT,WAIT,ACT,PRE,HIT,MISS,CONFLICT,REF,FREEZE,MUX,BUS,
  PAYLOAD,LOGICAL,IBUS,IPEAK,CHUNK,BARRIER,DENIED,DOWN,OOO,GAP,PAIRS,
  FIRSTRET,LASTRET,BUSY,PARTIAL,MAXGAP,DRAMRETURN,FIRSTISSUE,LASTISSUE,NSTATS};
struct Stream {
  Lane bank[4]{};
  int n,pu,dc,lanes,slots,limit,cap,latency,ports,reorder,input,bw,chunk,zwidth,sync,share,refresh;
  int cycle=0,dt=0,rr=0,ir=0,seq=0,allowed=0;
  Time stat[NSTATS]{},from[4]{},until[4]{};
  Device* dev;
  int expected_reads; 
  int rd,act,pre,ref,refi,rfc,rp,bl,phase=0,resume=0,lastpre=-1000;
  int opened[4]{-1,-1,-1,-1};
  FILE *cmd=nullptr,*req=nullptr,*ret=nullptr,*beats=nullptr,*buf=nullptr;
  Stream(Device*d,const int*k,const char* root):dev(d){
    n=k[0];pu=k[1];dc=k[2];lanes=k[3];slots=k[4];limit=k[5];cap=k[6];latency=k[7];
    ports=k[8];reorder=k[9];input=k[10];bw=k[11]/2;chunk=k[12]/2;zwidth=k[13]/2;
    sync=k[14];share=k[15];refresh=k[16];expected_reads=k[17];
    if(dev){
      auto m=dev->dram;
      rd=m->m_commands("RD");act=m->m_commands("ACT");pre=m->m_commands("PRE");ref=m->m_commands("REFab");
      refi=m->m_timing_vals("nREFI");rfc=m->m_timing_vals("nRFC");rp=m->m_timing_vals("nRP");bl=m->m_timing_vals("nBL");
    }
    if(root && *root){
      auto open=[&](string name,const char* header){
        auto f=fopen((string(root)+"/"+name+"_trace.csv").c_str(),"w");
        assert(f);fprintf(f,"%s\n",header);return f;
      };
      cmd=open("dram_command","dram_cycle,global_time_ps,command,request_id,bank_id,row,column,pseudo_channel");
      req=open("weight_request","request_id,bank_id,matrix_type,tile_id,dot_id,global_row,column_start,column_count,physical_address,useful_bytes,transaction_bytes,earliest_issue_ps,accepted_ps");
      ret=open("weight_completion","request_id,bank_id,command_issue_ps,completion_ps,fifo_pu_cycle,returned_bytes,status");
      beats=open("mac_beat","pu_cycle,bank_id,request_id,global_column,elements,operation,global_row");
      buf=open("fifo","pu_cycle,bank_id,reserved_bytes,available_bytes,allocated_bytes,outstanding,stall");
    }
  }
  ~Stream(){for(auto f:{cmd,req,ret,beats,buf})if(f)fclose(f);}
  void start(int b,int op,int tile,int dot,int row,int col,int length,int addr){
    auto& x=bank[b];assert(!x.live&&x.fifo.empty()&&addr%32==0);
    x.op=op;x.tile=tile;x.dot=dot;x.row=row;x.col=col;x.length=length;x.base=addr;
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
      Fragment f{++seq,x.next,min(16,x.length-x.next),0,x.since,Time(cycle)*pu};
      if(dev){
        f.addr=dev->decode(a);
        assert(f.addr[4]==b && f.addr[0]+f.addr[1]+f.addr[2]+f.addr[3]==0);
      }
      if(req)fprintf(req,"%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,32,%lld,%lld\n",f.id,b,
        x.op==0?"Gate":x.op==1?"Up":"Down",x.tile,x.dot,x.row,x.col+f.offset,f.n,a,f.n*2,f.generated,f.accepted);
      x.next+=f.n;x.since=-1;x.fifo.push_back(move(f));x.pending++;x.inflight++;
      stat[ACCEPT]++;stat[ALLOC]=max(stat[ALLOC],Time(x.fifo.size()*32));
      stat[OUT]=max(stat[OUT],Time(x.inflight));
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
        if(ret)fprintf(ret,"%d,%d,%lld,%lld,%d,32,OK\n",f.id,b,f.issue,f.due,cycle);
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
    if(buf)fprintf(buf,"%d,%d,%d,%d,%zu,%d,%d\n",cycle,b,32*x.inflight,bytes,32*x.fifo.size(),x.inflight,!available);
    return min(lanes,available);
  }
  // I2 broadcasts equal spans. I3 writes the local chunk at the end of the cycle.
  void operands(int* take,bool* blocked){
    int off[4]{},need[4]{},left=bw;
    for(int b=0;b<n;b++){
      auto& x=bank[b];
      if(!x.live||blocked[b])continue;
      if(x.op==2){
        if(take[b]>zwidth)stat[ZWAIT]++;
        take[b]=min(take[b],zwidth);
        if(take[b])stat[DOWN]++;
      }else if(input==2){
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
      if(beats)fprintf(beats,"%d,%d,%d,%d,%d,%s,%d\n",cycle,b,f.id,x.col+x.pos,k,x.op==0?"Gate":x.op==1?"Up":"Down",x.row);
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
      memory(now);
      bool all=true,blocked[4]{};
      int take[4]{},ready[4]{};
      for(int b=0;b<n;b++)all&=bank[b].live&&bank[b].op!=2&&bank[b].serial==allowed+1;
      if(sync&&all)allowed++;
      for(int b=0;b<n;b++){
        auto& x=bank[b];if(!x.live)continue;
        if(sync&&x.op!=2&&x.serial>allowed){blocked[b]=true;stat[BARRIER]++;continue;}
        generate(b);
        if(!dev)fixed(b);
        ready[b]=take[b]=arrive(b,now);
        if(!take[b])stat[WEIGHT]++;
      }
      operands(take,blocked);
      for(int b=0;b<n;b++){
        if(ready[b]&&!take[b])stat[INPUT]++;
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
Stream* stream_create(Device*d,const int*k,const char* root){return new Stream(d,k,root);}
void stream_start(Stream*s,int b,int op,int tile,int dot,int row,int col,int length,int addr){s->start(b,op,tile,dot,row,col,length,addr);}
int stream_advance(Stream*s,int stop,int* out){return s->advance(stop,out);}
void stream_block(Stream*s,int b,int start,int end){s->from[b]=Time(start)*s->pu;s->until[b]=Time(end)*s->pu;}
void stream_stats(Stream*s,Time* out){copy_n(s->stat,NSTATS,out);}
void stream_close(Stream*s){delete s;}
}
