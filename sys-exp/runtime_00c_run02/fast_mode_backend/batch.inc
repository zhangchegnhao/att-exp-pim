// Preserve the original Python batch submission order, credit retry, first-poll tick and UID order.
extern "C" int pack_batch(Time* op,int n,Time at,Time* dst){
    auto& d=*uni;
    d.advance(max(at,d.now));
    Time deadline=d.now+1000000*d.ck;
    vector<pair<Time,int>> live;
    int i=0,done=0;
    while(done<n){
        while(i<n){
            auto* o=op+4*i;
            if(o[0]<0||o[0]>2||o[2]<0||o[2]>1||o[3]<1||o[3]>32)return -1;
            auto id=d.add(o[0],o[1],o[2],at,i,o[3]);
            if(id<0)return -1;
            if(!id)break;
            live.emplace_back(id,i++);
        }
        d.advance((d.now/d.ck+1)*d.ck);
        size_t left=0;
        for(auto [id,j]:live){
            Reply r;
            if(!d.take(id,r)){live[left++]={id,j};continue;}
            assert(r.uid==id && !d.take(id,r));
            memcpy(dst+16*j,&r,sizeof(r));dst[16*j+15]=d.now;++done;
        }
        live.resize(left);
        if(d.now>=deadline)return -2;
    }
    return done;
}
