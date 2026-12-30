from util_final import *
z=np.load(R/'counts.npy').reshape(60,16,48,128)
maps={t:{key(x):x for x in rows(R/(t+'_expert_placement.csv'))} for t in ['hot','cold']}
mask=np.array([k in maps['cold'] for k in np.ndindex(48,128)]).reshape(48,128)
stats=[];inv=[];layers=[];physical=[];stacks=[];slices=[];experts=defaultdict(list)
for ph,sl in [('PREFILL',slice(0,1)),('DECODE',slice(1,16))]:
 for i in range(7):
  case='K'+str(i) if i else 'ALL'
  g=z[10*i-10:10*i if i else None,sl] if i else z[:,sl]
  t=g.sum((0,1));a=(g>0).sum((0,1));c=int(t[mask].sum());n=int(t.sum());cc=int(a[mask].sum());nc=int(a.sum())
  if not i:
   ref=read(R/(ph.lower()+'_trace_validation.json'))
   assert (c,n,cc,nc)==tuple(ref[k] for k in ['cold','selections','cold_calls','calls'])
  stats.append(dict(case=case,phase=ph,cold=c,selections=n,identity_ratio=.25,cold_activation=c/n,cold_per_token_layer=8*c/n,token_task_ratio=c/n,cold_linear_FLOPs=c*9437184,total_linear_FLOPs=n*9437184,cold_FLOP_ratio=c/n))
  inv.append(dict(case=case,phase=ph,cold_calls=cc,calls=nc,invocation_ratio=cc/nc))
  for l in range(48):
   v=t[l,mask[l]].sum()
   layers.append(dict(case=case,phase=ph,layer=l,cold=v,total=t[l].sum(),ratio=v/t[l].sum(),calls=a[l].sum(),cold_calls=a[l,mask[l]].sum()))
  for tag,loc in maps.items():
   for k,x in loc.items():
    if not i:experts[tag].append(dict(phase=ph,layer=k[0],expert=k[1],stack=x['stack_id'],slice=x.get('slice_id',''),ecg=x.get('ecg_uid',''),rows=t[k],calls=a[k]))
   for st in range(6):
    keys=[k for k,r in loc.items() if int(r['stack_id'])==st]
    stacks.append(dict(case=case,phase=ph,kind=tag,stack=st,rows=sum(t[k] for k in keys),calls=sum(a[k] for k in keys)))
  by=defaultdict(Counter)
  for r in rows(R/'expert_ecg_mapping.csv'):
   k=(int(r['layer_id']),json.loads(r['expert_ids']));v=dict(rows=t[k].sum(),calls=a[k].sum())
   physical.append(dict(case=case,phase=ph,ecg=r['ecg_uid'],stack=r['stack_id'],die=r['die_id'],slice=r['slice_id'],**v))
   by[r['stack_id'],r['die_id'],r['slice_id']].update(v)
  assert len(by)==96 and sum(r['rows'] for r in by.values())==c
  slices.extend(dict(case=case,phase=ph,stack=k[0],die=k[1],slice=k[2],**v) for k,v in by.items())
types=defaultdict(Counter)
for r in rows(R/'task_type_requests.csv'):types[r['phase'],r['task_type']].update(cold=int(r['cold']),total=int(r['total']))
for k,v in [('cold_activation_statistics_verified',stats),('cold_invocation_statistics_verified',inv),('layer_workload_distribution',layers),('physical_ecg_workload_distribution',physical),('stack_task_distribution',stacks),('slice_task_distribution',slices),('ecg_evaluation_load',[r for r in physical if r['case']=='ALL']),('task_type_distribution',[dict(phase=p,task_type=t,**v,ratio=v['cold']/v['total']) for (p,t),v in sorted(types.items())])]:write(k+'.csv',v)
for k,v in experts.items():write(k+'_expert_task_distribution.csv',v)
link('physical_ecg_workload_distribution.csv','ecg_task_distribution.csv')
