from bench02 import *
import gc
assert j('fast_exec')==j('detailed_exec') and j('exp_buffer_reuse_tests')['cases'][1]['acks']==2226
core.T=TMP/'fastbuild';ms.TMP=TMP/'fastinstances'
m=ms.Stacks();w=ne.Workload(FINAL,SRCGPU)
x=next(a for a in w.get_expert_dispatch('K6-00',0,31).to_pylist() if a['expert_id']==26)
assert x['expert_token_count']==2226 and x['cold']
class Monitor(ne.Link):
 def transfer(self,*args,**kwargs):
  r=super().transfer(*args,**kwargs)
  if len(self.records)%32==0:
   gc.collect()
   print('checkpoint',len(self.records)//2,resource.getrusage(0).ru_maxrss,flush=True)
  return r
link=Monitor(m);t=clock();g=ne.group(m,link,w,x)
wall=(clock()-t)*1e-9;m.engine.validate(len(m.uids),serial=True)
assert g['returned']==2226 and len(m.uids)==6678 and g['peak']==1
write('long_local_exp.csv',g['records'])
save('long_group_diagnostic.json',dict(scope='EXACT_FAST isolated native PU stress with unchanged run01 Link boundary stimuli. No E2 timing or system claim.',batch=x['batch_id'],group=g['uid'],returned=g['returned'],credit=g['peak'],retries=g['retries'],domains=m.results(),wall_s=wall,peak_RSS_KiB=resource.getrusage(0).ru_maxrss,engine_events=len(m.uids),end_ps=m.now,records_sha256=sha(Q/'long_local_exp.csv'),totals={k:sum(r[k] for r in g['records']) for k in ['MACs','weight_B','returns']}))
