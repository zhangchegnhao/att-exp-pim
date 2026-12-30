from native_exp import *
def trial():
 w=Workload(FINAL,SRCGPU);m=Stacks();link=Link(m);chosen={}
 for st in range(6):
  for l in range(8*st,8*st+8):
   for x in w.get_expert_dispatch('K6-00',6,l).to_pylist():
    if x['cold'] and x['expert_token_count']==1 and int(w.loc[l,x['expert_id']][1]['stack_id'])==st:
     chosen[st]=x;break
   if st in chosen:break
 assert len(chosen)==6
 ret=[]
 for st,x in chosen.items():
  before=m.results();test=group(m,link,w,x);after=m.results()
  assert all(a['internal_B']-b['internal_B']==(9437184 if i==st else 0) for i,(a,b) in enumerate(zip(after,before)))
  ret.append(test)
 m.engine.validate(len(m.uids),serial=True)
 save('native_six_stack_dispatch.json',dict(status='PASS',scope='single selected cold decode row per stack, in layer order, independent inputs',groups=ret,timeline=m.timeline(),stats=after,messages=link.records))
if __name__=='__main__':trial()
