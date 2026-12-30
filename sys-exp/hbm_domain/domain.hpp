#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <queue>
#include <memory>
#include <cstdint>
// A controller extension using the selected IDRAM as the only DRAM state
// machine. Flat addresses are decoded again by the original HBM3-PIM mapper.
struct Reply {
    Time uid,port,address,wr,generated,accepted,issue,start,end,visible,version,bank,tag,wait,valid;
};
static_assert(sizeof(Reply)==15*sizeof(Time));
struct Entry {
    Reply r; AddrVec_t a;
    int why=0;
};
struct Cell { int row=-1; Time read=0,write=0,hold=0; };
struct Ctrl {
    deque<Entry> q;
    Time ca=0,dq[2]{},resume=0,lastpre=-100000;
    int phase=0,out=0;
};
struct Finish {
    Reply r;
    bool operator<(const Finish& x)const{return tie(r.visible,r.uid)>tie(x.r.visible,x.r.uid);}
};
struct DomainStats {
    Time act=0,pre=0,rd=0,wr=0,internal=0,refresh=0,accepted=0,rejected=0,completed=0,
    qwait=0,ca=0,external=0,local=0,conflicts=0,arbitration=0,logical_r=0,logical_w=0,
    physical_r=0,physical_w=0,external_B=0,local_B=0,peak=0,refresh_wait=0;
};
struct Domain {
    Device*d; IDRAM*m; Ctrl c[16];Cell cell[1024];
    Time portfree[1024]{},tick=0,now=0,seq=0,expBase=0,offset=0;
    int ck,refi,rfc,rp,rcdr,rcdw,wr,cl,cwl,bl,act,pre,ref,rd,write;
    int owner[64],depth,attps,expps,attB,expB,slots,exp_limit;
    DomainStats stats;
    priority_queue<Finish> flight;
    unordered_map<Time,Reply> callbacks;
    unordered_map<Time,Time> versions;
    unordered_set<Time> writing;
    FILE* events=nullptr;
    Domain(const char* file,int* map,int* p,const char* path):d(new Device(file)),m(d->dram){
        copy_n(map,64,owner);
        depth=p[0];attps=p[1];expps=p[2];attB=p[3];expB=p[4];slots=p[5];exp_limit=p[6];
        assert(depth>0&&attB>0&&expB==32&&slots==4&&exp_limit>0);
        auto v=[&](const char* key){return m->m_timing_vals(key);};
        ck=v("tCK_ps");refi=v("nREFI");rfc=v("nRFC");rp=v("nRP");
        rcdr=v("nRCDRD");rcdw=v("nRCDWR");wr=v("nWR");cl=v("nCL");cwl=v("nCWL");bl=v("nBL");
        act=m->m_commands("ACT");pre=m->m_commands("PRE");rd=m->m_commands("RD");write=m->m_commands("WR");ref=m->m_commands("REFab");
        if(*path){events=fopen(path,"w");assert(events);fprintf(events,"time_ps,channel,resource,action,uid,bank,until_ps\n");}
    }
    void log(int ch,const char* resource,const char* action,Time id,int bank,Time until){
        if(events)fprintf(events,"%lld,%d,%s,%s,%lld,%d,%lld\n",tick*ck,ch,resource,action,id,bank,until);
    }
    int add(int port,Time a,bool w,Time gen,int tag,int valid){
        if(a<0||a>=(1LL<<34)||a%32||port<0||port>2||owner[a>>28]!=port||(port==2&&w)||valid<=0||valid>32||gen>now||gen<0)return -1;
        auto& ct=c[a>>30];
        if(ct.out>=depth){stats.rejected++;return 0;}
        int b=a>>24;
        auto av=d->decode(a);
        assert((av[0]*64+av[1]*32+av[2]*16+av[3]*4+av[4])==b);
        Reply r{++seq,port,a,w,gen,now,0,0,0,0,0,b,tag,0,valid};
        ct.q.push_back({r,move(av)});
        stats.accepted++;stats.peak=max(stats.peak,Time(++ct.out));
        return seq;
    }
    void complete(Time t){
        while(!flight.empty()&&flight.top().r.visible<=t){
            auto r=flight.top().r;flight.pop();
            if(r.wr){assert(writing.erase(r.address)==1);versions[r.address]=r.version;}
            assert(callbacks.emplace(r.uid,r).second);stats.completed++;--c[r.address>>30].out;
        }
    }
    bool take(Time id,Reply& out){
        auto it=callbacks.find(id);if(it==callbacks.end())return false;
        out=it->second;callbacks.erase(it);return true;
    }
    void command(int op,const AddrVec_t&a,Time id,int b){
        int h=a[0];auto& ct=c[h];Time t=tick*ck;
        assert(t>=ct.ca&&m->check_ready(op,a));
        m->issue_command(op,a);
        ct.ca=t+(op==act?2:1)*ck;stats.ca+=ct.ca-t;
        log(h,"CA",string(m->m_commands(op)).c_str(),id,b,ct.ca);
        if(op==act){
            assert(cell[b].row<0);cell[b].row=a[5];cell[b].read=t+rcdr*ck;cell[b].write=t+rcdw*ck;stats.act++;
        }else if(op==pre){
            assert(cell[b].row>=0&&cell[b].hold<=t);cell[b].row=-1;ct.lastpre=t;stats.pre++;
        }else if(op==ref)stats.refresh++;
        else if(op==rd)stats.rd++;
        else if(op==write)stats.wr++;
    }
    void maintenance(int h,Ctrl& ct,Time t){
        stats.refresh_wait++;
        if(!ct.phase||ct.ca>t)return;
        for(int j=0;j<64;j++){
            int b=h*64+j;
            if(cell[b].row<0)continue;
            AddrVec_t a{h,j/32,(j/16)%2,(j/4)%4,j%4,cell[b].row,0};
            if(cell[b].hold<=t&&m->check_ready(pre,a))command(pre,a,0,b);
            return;
        }
        if(t<ct.lastpre+rp*ck)return;
        AddrVec_t a{h,ct.phase-1,-1,-1,-1,-1,-1};
        if(m->get_preq_command(ref,a)==ref&&m->check_ready(ref,a)){
            command(ref,a,0,-1);
            if(++ct.phase==3){ct.phase=0;ct.resume=t+rfc*ck;}
        }
    }
    void run(int h,Ctrl&ct,Time t){
        // One head per bank. The oldest eligible command wins the CA slot.
        uint64_t seen=0;
        for(size_t i=0;i<ct.q.size();){
            auto& e=ct.q[i];auto& r=e.r;auto& a=e.a;int b=r.bank;
            auto& s=cell[b];uint64_t bit=1ULL<<(b%64);
            if(seen&bit){++i;continue;} seen|=bit;
            auto wait=[&](const char* res,Time last){
                stats.conflicts++;stats.arbitration+=ck;r.wait+=ck;
                log(h,res,"WAIT",r.uid,b,last);++i;
            };
            if(writing.count(r.address)){wait("RAW",s.hold);continue;}
            int target=r.wr?write:rd;
            int op=m->get_preq_command(target,a);
            if(t<s.hold){wait("BANK",s.hold);continue;}
            if(op!=target||!r.port){
                if(t<ct.ca){wait("CA",ct.ca);continue;}
                if(!m->check_ready(op,a)){wait("IDRAM",t+ck);continue;}
                if(op!=target){command(op,a,r.uid,b);++i;continue;}
            }
            assert(s.row==a[5]);
            if(t<(r.wr?s.write:s.read)){wait("RCD",r.wr?s.write:s.read);continue;}
            if(!r.port){
                auto& free=ct.dq[a[1]];
                Time begin=t+(r.wr?cwl:cl)*ck;
                if(begin<free){wait("DQ_TSV",free);continue;}
                command(op,a,r.uid,b);
                r.start=begin;r.end=free=begin+bl*ck;stats.external+=r.end-r.start;stats.external_B+=32;
                log(h,"DQ_TSV","RESERVE",r.uid,b,r.end);
            }else{
                // Local column select after legal activation. No external CAS.
                int key=r.port==1?b/16*16:b/4*4+(b%4)%exp_limit;
                auto& free=portfree[key];
                if(free>t){wait("LOCAL",free);continue;}
                int period=r.port==1?attps:expps;
                int bytes=r.port==1?attB:expB;
                r.start=(t+period-1)/period*period;
                r.end=free=r.start+((32+bytes-1)/bytes)*period;
                stats.internal++;stats.local+=r.end-r.start;stats.local_B+=32;
                log(h,"LOCAL",r.wr?"LWR":"LRD",r.uid,b,r.end);
            }
            r.issue=t;r.visible=r.end+(r.wr?wr*ck:0);s.hold=r.visible;
            if(r.wr){r.version=versions[r.address]+1;assert(writing.insert(r.address).second);}
            else r.version=versions.count(r.address)?versions.at(r.address):0;
            stats.qwait+=t-r.accepted;
            (r.wr?stats.logical_w:stats.logical_r)+=r.valid;
            (r.wr?stats.physical_w:stats.physical_r)+=32;
            flight.push({r});ct.q.erase(ct.q.begin()+i);
        }
    }
    void advance(Time target){
        assert(target>=now);
        while((tick+1)*ck<=target){
            ++tick;m->tick();Time t=tick*ck;complete(t);
            bool refresh=tick%refi==0;
            for(int h=0;h<16;h++){
                auto& ct=c[h];
                if(refresh){assert(!ct.phase&&t>=ct.resume);ct.phase=1;}
                if(ct.phase||t<ct.resume)maintenance(h,ct,t);
                else if(!ct.q.empty())run(h,ct,t);
            }
        }
        complete(target);now=target;
    }
};
static Domain* uni=nullptr;
extern "C" {
void setup_domain(const char*file,int* map,int* p,const char* path){
    if(uni){assert(uni->seq==uni->stats.completed&&uni->callbacks.empty());if(uni->events)fclose(uni->events);delete uni;}
    uni=new Domain(file,map,p,path);
}
Device* device(const char*){assert(uni);return uni->d;}
void advance_to(Time ps){uni->advance(ps);}
int submit(int port,Time a,int wr,Time gen,int tag,int valid){return uni->add(port,a,wr,gen,tag,valid);}
int receive(Time id,Reply*out){return uni->take(id,*out);}
int state(int b){return uni->cell[b].row;}
Time version(Time a){return uni->versions.count(a)?uni->versions[a]:0;}
void counters(Time* out){memcpy(out,&uni->stats,sizeof(DomainStats));if(uni->events)fflush(uni->events);}
Time clock_ps(){return uni->now;}
void exp_attach(Time base,Time offset){uni->expBase=base;uni->offset=offset;}
}
