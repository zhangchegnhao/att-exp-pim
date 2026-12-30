from contract import *
import native3 as n
n.activate();n.reg=jf('stack_resource_registry');n.w=n.e.Workload(FINAL,SRCGPU);n.kv=csvf('kv_cache_mapping')
n.tm.Fabric=n.Sink;n.Bus.offer=n.offer
n.out=[];n.hand=[];t=time.perf_counter()
n.shared=n.e.Stacks()
n.attention('K3-02','conservative','slow',[0,2],2)
n.expert('K3-02','conservative','normal',10,31)
for i,r in enumerate(n.out):
 assert not i or r['t']==n.out[i-1]['finish']
 r['seq']='K3-02-mixed'
write('mixed_fast_blind.csv',n.out);write('mixed_fast_blind_acks.csv',n.hand)
save('mixed_fast_blind_cost.json',dict(seconds=time.perf_counter()-t,tasks=len(n.out)))
