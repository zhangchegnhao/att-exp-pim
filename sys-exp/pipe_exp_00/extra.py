from pu import *
from collections import deque
results=[]
for b,l,t in [('K5-03',10,REF*3-2321000),('K1-04',31,1389000),('K2-04',47,5111111)]:
 seq=b+'-prefix';u=Native(b,seq);m=Waves(u,t);pred=Waves(start=t)
 flows=defaultdict(deque);cap=next(int(x['page_B']) for x in table('runtime_memory_lifetime') if x['case']==b[:2]+'_Prefill' and x['tensor']=='cold FP16 contiguous')
 for r in w.get_expert_dispatch(b,0,l).to_pylist():
  if not r['cold']:continue
  ex=r['expert_id'];p=w.loc[l,ex][1];st,sl,g,slot=[int(p[k]) for k in ['stack_id','slice_id','ecg_id','slot']]
  for i,token in enumerate(r['original_token_indices']):
   if len(flows[sl])>=8:break
   flows[sl].append(dict(st=st,sl=sl,g=g,slot=slot,op='EXP',expert=ex,layer=l,token=token,source_rows=r['expert_token_count'],ordinal=i))
 assert len(flows)==2
 for wave in range(8):
  jobs=[]
  for lane,fifo in enumerate(flows.values()):
   if not fifo:continue
   x=fifo.popleft();x.update(group='A',case='prefix',wave=wave,slow=False,lane=lane);jobs.append(x)
  if sum(x['source_rows']*4096 for x in jobs)>cap:
   flows[jobs[1]['sl']].appendleft(jobs.pop())
  real=m.wave(jobs);u.close(real);sim=pred.wave(jobs)
  for x,y in zip(real,sim,strict=True):
   assert x['local_busy_ps']==y['local_busy_ps'] and x['completed']==y['completed']
   results.append(dict(sequence=seq,wave=wave,lane=x['lane'],width=len(jobs),core_pct=abs(y['core']/x['core']-1)*100,barrier_pct=abs((pred.t-sim[0]['origin'])/(m.t-real[0]['origin'])-1)*100,cumulative_pct=abs((pred.t-t)/(m.t-t)-1)*100,native_end=m.t,model_end=pred.t))
 m.check();pred.check();print(seq,m.t,pred.t)
write('extra_native.csv',events);write('extra_acks.csv',handoff);write('extra_validation.csv',results)
stats={k:summary([r[k] for r in results]) for k in ['core_pct','barrier_pct','cumulative_pct']}
save('extra_validation.json',dict(metrics=stats,passed=all(x['mean']<=5 and x['p95']<=10 for x in stats.values()),description='additional release phases and actual dispatch prefixes. Only PU and B3, excludes GPU casts. No refit.'))
