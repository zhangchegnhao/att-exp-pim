// Exact specialization of 02/05 S0 and 01 Phase.issue for full d128 pages.
// A call advances one eight-word arbitration quantum. Times are tCK, ps, PU cycles.
#include <algorithm>
#include <cassert>
#include <cstdint>
using namespace std;
using I=int64_t;
inline I up(I n,I d){return (n+d-1)/d;}
struct Rank{
 I open[16],act[16],pre[16],cas[16],load[16],cmd,nextact,rd,wr,link,last,ref,barrier,service;
 I window[4],inflight[16],nw,nf,peak,ACT,PRE,RD,REF,hit,miss,conflict,timing,ret;
 void close(int b,I t){
  t=max({cmd,t,pre[b],last+2});open[b]=-1;cmd=barrier=t+1;act[b]=max(act[b],t+19);PRE++;
 }
 void refresh(I t){
  while(t>=ref){
   I a=max(cmd,ref);
   for(int b=0;b<16;b++)if(open[b]>=0)close(b,a);
   cmd=max({a,cmd,*max_element(act,act+16)})+456;
   barrier=cmd-455;ref+=5070;REF++;t=max(t,cmd);
  }
 }
 int prepare(int b,I row,I arr){
  I a=max(cmd,arr);refresh(a);
  if(open[b]==row)return 0;
  int result=open[b]<0?1:2;
  if(open[b]>=0)close(b,a);
  I t=max({a,cmd,act[b],nextact,nw==4?window[0]+39:I(0)});
  refresh(t);t=max(cmd,t);ACT++;
  if(nw==4){for(int i=0;i<3;i++)window[i]=window[i+1];nw--;}
  window[nw++]=t;open[b]=row;last=cas[b]=t;nextact=t+4;act[b]=t+63;pre[b]=t+45;
  cmd=barrier=t+1;return result;
 }
 I read(int b,I addr,I now){
  I at=now*2000;
  int drop=0;while(drop<nf && inflight[drop]<=at)drop++;
  if(!drop && nf==16){at=inflight[0];drop=1;}
  if(drop){nf-=drop;for(int i=0;i<nf;i++)inflight[i]=inflight[i+drop];}
  I arr=up(at,769),row=addr/1024;
  int type=prepare(b,row,arr);
  I t,before;
  while(true){
   before=max(rd,cas[b]+19);
   t=max({cmd,arr,before,up(link,769)-21});
   if(t<ref)break;
   refresh(t);type=prepare(b,row,cmd);
  }
  assert(open[b]==row && t>=cmd && (t+21)*769>=link);
  I lim=max(arr,barrier);timing+=max(I(0),before-lim);ret+=t-max(before,lim);
  cmd=barrier=t+1;link=(t+21)*769+service;
  inflight[nf++]=link;peak=max(peak,nf);
  rd=t+4;wr=max(wr,t+17);pre[b]=max(pre[b],t+8);
  RD++;load[b]+=32;
  if(type==0)hit++;else if(type==1)miss++;else conflict++;
  return up(link,2000);
 }
};
struct Core{
 I next,finished,stamp[8],memory,operand,raw,fill,drain,context,gw,gr,page[2];
 I origin,bank,base,r,pv,gather,k,t,awake[4][8],free[2],prior[256],partial[8][128],end;
 I until,readfree,ready_window;
 void wait(I due,I& stat){if(due>t){stat+=due-t;t=due;}}
 void issue(int i,I available){
  int row=pv?i%128:i/32*4+i%4,off=pv?0:i%32/4;
  I ready=max({available-origin,free[i%2],i?prior[i-1]+1:I(0)});
  prior[i]=ready;
  for(int h=0;h<r;h++){
   wait(ready+1,(i||h)?memory:fill);
   wait(r*(pv?2:8)+1,operand);
   wait(awake[row%4][h],off?raw:context);
   if(pv && i>=128){
    I start=max({partial[h][row],readfree,t+9});
    readfree=start+1;assert(start<=t+9);
   }
   awake[row%4][h]=t+3;
   if(pv || off==7){
    I finish=t+14; // 10 stages, feedback=3, result access=1
    if(pv && i<128)partial[h][row]=finish;
    if(i==255)stamp[h]=origin+finish;
    end=finish;
   }
   t++;
  }
  free[i%2]=t;
 }
 void run(Rank& d,I now){
  I a[8],ans[8];int order[8];
  for(int j=0;j<8;j++){
   int i=k+j;
   int m=!pv?(i/32*4+i%4)*8+i%32/4:!gather?256+i:
    256+i/128*128+(i%64)/4*8+(i%128)/64*4+i%4;
   a[j]=base+32*m;order[j]=j;
  }
  int b=bank;
  sort(order,order+8,[&](int x,int y){
    bool u=a[x]/1024==d.open[b],v=a[y]/1024==d.open[b];
    return u!=v?u:a[x]<a[y];});
  for(int j:order){ans[j]=d.read(b,a[j],now);if(gather)gw=max(gw,ans[j])+1;}
  k+=8;
  if(gather){
   if(k%64){next=max(now,up((d.cmd-1)*769,2000));return;}
   for(int i=k-64;i<k;i++){
    gr=max({gw,gr,origin+(i>=8?prior[i-8]:0)})+1;
    issue(i,gr+1);
   }
   page[k/64%2 ^ 1]=gr;
   next=max(now,page[k/64%2]);
  }else{
   for(int i=k-8;i<k;i++)issue(i,ans[i%8]);
   next=max(now,origin+prior[k-1]);
  }
  if(k==256){drain=end-t;finished=origin+end;}
 }
};
extern "C" void quantum(Core* c,Rank* d,I now){c->run(*d,now);}
extern "C" int sizes(){return sizeof(Rank)/8;}
