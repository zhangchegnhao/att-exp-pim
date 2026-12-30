from bench02 import *
import probe_att
from fast_mode_backend.adapter import activate
def run(mode):
 if mode=='fast':activate()
 # Independent controlled tests include actual RAW, refresh, command conflicts and queue saturation.
 ms.test()
 for k in ['global_clock_validation','persistent_dram_state_tests','multi_stack_timing_validation','refresh_and_resource_tests']:
  save(mode+'_'+k+'.json',j(k))
 m=ms.Stacks();all_ops=[];t=clock()
 for st in range(6):
  d=m.select(st)
  for p in (0,1,2):
   a=d.base[p];ops=[(p,a+((i%4)<<24)+((i//7)%3)*1024+(i%7)*32, bool(i%3==0 and p!=2),32) for i in range(128)]
   all_ops.extend(m.probe(st,f's{st}_{p}',ops))
 elapsed=clock()-t
 assert len(all_ops)==6*3*128
 save(mode+'_mixed.json',dict(records=all_ops,domains=m.results(),timeline=m.timeline(),banks=digest([[lib.state(i) for i in range(1024)] for lib in m.libs])))
 if mode=='fast':
  assert reject(m.select(0).batch,[(1,0,False,32)])
 t=clock();probe_att.main();att=clock()-t
 for k in ['att_credits.csv','native_contexts.json','att_output_events.csv','att_queries.csv','att_streaming_kv_tests.json','att_page_writes.csv']:
  shutil.copyfile(Q/k,Q/(mode+'_'+k))
 save(mode+'_host.json',dict(mixed_ns=elapsed,att_ns=att))
if __name__=='__main__':run(sys.argv[1])
