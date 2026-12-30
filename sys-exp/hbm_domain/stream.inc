// Frozen FIFO generation, arrival, operand arbitration and consumption remain
// in ecg_stream.h. This boundary only connects pending fragments to the domain.
static FILE* sink=nullptr;
extern "C" void trace_exp(const char* file){
    if(sink)fclose(sink);
    sink=*file?fopen(file,"w"):nullptr;
    if(sink)fprintf(sink,"uid,fragment,task,token,expert,ecg,matrix,address,generated_ps,accepted_ps,issue_ps,start_ps,complete_ps,fifo_ps\n");
}
void Stream::memory(Time now){
    assert(dev==uni->d && dc==uni->ck && pu==uni->expps && speed==uni->expB && maxActive==uni->slots && aggregate==speed*maxActive);
    uni->advance(uni->offset+now);
}
void Stream::supply(Time now){
    int live_count=0;
    for(int b=0;b<n;b++){
        auto& x=bank[b];if(!x.pending)continue;
        for(auto& f:x.fifo){
            if(f.issue>=0)continue;
            if(!f.domain_id){
                Time addr=uni->expBase+x.base+2*f.offset;
                f.domain_id=uni->add(2,addr,false,f.generated+uni->offset,f.id,gran);
                assert(f.domain_id>=0);
                if(!f.domain_id)break;
            }
            Reply r;
            if(!uni->take(f.domain_id,r))continue;
            assert(r.tag==f.id&&r.visible<=now+uni->offset&&r.end-r.start==pu);
            if(sink)fprintf(sink,"%lld,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%lld\n",
                r.uid,f.id,f.task,f.token,f.expert,f.ecg,x.op,r.address,r.generated,r.accepted,r.issue,r.start,r.visible,uni->offset+now);
            issue(b,f,r.start-uni->offset,r.visible-r.start);
            stat[PHY]+=gran;payload[b]+=gran;bankActive[b]++;live_count++;
            if(win)(*win)[physical[b]][SUPPLY]++;
        }
    }
    stat[STREAM]+=live_count;stat[STREAMWALL]+=live_count>0;
    stat[MAXBANKS]=max(stat[MAXBANKS],Time(live_count));
    stat[STREAMPEAK]=max(stat[STREAMPEAK],Time(live_count*gran));
}
