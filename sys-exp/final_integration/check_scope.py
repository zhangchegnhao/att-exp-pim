from trace_final import *
stats=[]
for split in ['PROFILE','PROFILE_VALIDATION','EVALUATION']:
 for phase in schema['phases']:
  total=0;err=0
  for batch in sorted({x['batch_id'] for x in lines(D/(split.lower()+'_manifest.jsonl'))}):
   p=D/'results'/('evaluation' if split=='EVALUATION' else 'profiling')/'batches'/batch/(phase+'_router.parquet')
   for b in tr.stream(p,['router_weights','selected_expert_ids']):
    w,i=[b.column(k).values.to_numpy().reshape(-1,8) for k in ('router_weights','selected_expert_ids')]
    err=max(err,check(i,w,'BF16'));total+=len(w)
  assert total==read(D/'router_trace_validation.json')['totals'][split+'_'+phase+'_rows']
  stats.append(dict(split=split,phase=phase,rows=total,max_error=err))
write('weight_scope.csv',stats)
