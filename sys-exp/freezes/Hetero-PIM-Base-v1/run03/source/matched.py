from contract import *
import native3 as n
n.activate();n.reg=jf('stack_resource_registry');n.w=n.e.Workload(FINAL,SRCGPU);n.kv=csvf('kv_cache_mapping')
n.tm.Fabric=n.Sink;n.Bus.offer=n.offer
measure=[]
for kind in ['exp','att']:
 n.out=[];n.hand=[];t=time.perf_counter()
 if kind=='att':n.attention('K1-00','reference','normal',[0],3)
 else:n.expert('K1-00','reference','normal',7)
 elapsed=time.perf_counter()-t
 r=data(kind+'_detail_train')
 assert len(r)==len(n.out)
 for a,b in zip(r,n.out):
  for k,v in b.items():assert a[k]==str(v)
 measure.append(dict(kind=kind,matched_tasks=len(r),L1_s=j(kind+'_detail_train_cost')['seconds'],L2_s=elapsed))
write('matched_wall.csv',measure)
