// A passive copy of issued replies, sorted by native UID = admission order.
// Replay at the original acceptance instants in ONE fresh or persistent stack.
extern "C" void clear_obs(){observed.clear();}
extern "C" void* snapshot_obs(){
 sort(observed.begin(),observed.end(),[](auto& a,auto& b){return a.uid<b.uid;});
 return &observed;
}
extern "C" long long joint(void* a,void* b,Time finish){
 auto& d=*uni; auto& x=*(vector<Reply>*)a;auto& y=*(vector<Reply>*)b;
 size_t i=0,j=0;vector<pair<int,Reply*>> ids;
 while(i<x.size()||j<y.size()){
  auto& r=(j==y.size()||(i<x.size()&&x[i].accepted<=y[j].accepted))?x[i++]:y[j++];
  d.advance(r.accepted);
  int id=d.add(r.port,r.address,r.wr,r.generated,r.tag,r.valid);
  if(id<=0)return -1;
  ids.emplace_back(id,&r);
 }
 d.advance(finish);
 for(auto [id,q]:ids){
  Reply r;
  if(!d.take(id,r))return -2;
  r.uid=q->uid;
  if(memcmp(q,&r,sizeof(Reply)))return -3;
 }
 observed.clear();return ids.size();
}
