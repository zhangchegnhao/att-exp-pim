import native3 as n
from contract import *
n.activate();n.reg=jf('stack_resource_registry');n.w=n.e.Workload(FINAL,SRCGPU);n.kv=csvf('kv_cache_mapping')
n.tm.Fabric=n.Sink;n.Bus.offer=n.offer
for k in ('att','exp'):
 n.out=[];n.hand=[];t=time.perf_counter()
 if k=='att':
  n.attention('K3-01','optimistic','normal',[0],15)
  n.attention('K4-00','reference','normal',[0],15)
 else:
  n.expert('K4-00','conservative','slow',8)
  n.expert('K5-01','reference','normal',46)
 write(k+'_fast_extra.csv',n.out);write(k+'_fast_extra_acks.csv',n.hand)
 save(k+'_fast_extra_cost.json',dict(seconds=time.perf_counter()-t,tasks=len(n.out)))
