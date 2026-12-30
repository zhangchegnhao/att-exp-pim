from contract import *
import native3 as n
n.activate();n.reg=jf('stack_resource_registry');n.w=n.e.Workload(FINAL,SRCGPU);n.kv=csvf('kv_cache_mapping')
n.out=[];n.hand=[]
n.Capture.check=lambda self:{}
n.expert('K1-00','reference','bypass',1)
n.attention('K1-00','reference','bypass',[0],1)
write('unmodified_local_backends.csv',n.out)
for r in n.out:
 a=next(x for x in data(('exp' if r['op']=='EXP' else 'att')+'_fast_bypass') if x['seq']==r['seq'] and int(x['t'])==r['t'])
 for k,v in r.items():assert a[k]==str(v),(k,a[k],v)

