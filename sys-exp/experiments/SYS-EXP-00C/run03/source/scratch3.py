from contract import *
def run():
 # A separate candidate Normal page pool for extra live temporaries, avoiding any reliance on allocator aliasing.
 reg={x['bank_uid']:x for x in jf('stack_resource_registry')['banks']}
 B={k:sum(x['case']==k and x['layer_id']=='0' for x in csvf('kv_context_mapping')) for k in ['K'+str(i) for i in range(1,7)]}
 caps=data('endpoint_capacity_scenarios');extra={};alloc=[];checks=0
 for x in caps:
  k=x['case'];sc=x['scenario'];L=1 if k.endswith('Decode') else (512 if k[1] in '135' else 2048)
  # pos IDs, angles, expanded angles, sin and cos temporaries and BF16 tables
  # Dispatch compaction triplets, indices and arange/inverse. One-hot already separately charged.
  if x['kind']=='Normal':
   p=align(4096*L+1024,16384);idx=align(512*B[k[:2]]*L,16384)
   extra[sc,k]=p+idx;x.update(pos_scratch_B=p,index_scratch_B=idx,adjusted_free_B=int(x['free_B'])-p-idx)
  else:x.update(pos_scratch_B=0,index_scratch_B=0,adjusted_free_B=int(x['free_B']))
 balances=extra.copy()
 with (A1/'runtime_bank_watermarks.csv').open() as fp:
  for r in csv.DictReader(fp):
   if r['kind']!='Normal':continue
   k=r['scenario'],r['case'];a=int(r['high_B']);b=int(r['usable_B'])
   assert a%16384==b%16384==0
   n=min(b-a,balances[k]);checks+=1
   if n:
    start=reg[r['uid']]['base']+a
    alloc.append(dict(scenario=k[0],case=k[1],bank=r['uid'],start=start,stop=start+n,offset=extra[k]-balances[k],size_B=n,old_high=a,new_high=a+n,limit=b))
    balances[k]-=n
 assert not any(balances.values())
 write('gpu_scratch_binding_v3.csv',alloc);write('endpoint_capacity_scenarios.csv',caps)
 v=j('runtime_capacity_validation_v3');old=min(int(r['free_B']) for r in caps if r['kind']=='Normal')
 normal=min(r['adjusted_free_B'] for r in caps if r['kind']=='Normal')
 stress=[normal-i for i in conf('assumptions.yaml')['capacity']['additional_pressure_B']];assert min(stress)>0
 v.update(before_gpu_scratch_normal_min_B=old,normal_min_free_B=normal,normal_global_pressure_remaining_B=stress,normal_checks=checks,scratch_ranges=len(alloc),gpu_scratch='position followed by index temps, private across whole step. extend GPU credit descriptor lifetime to [2,8), disjoint new_normal.')
 save('runtime_capacity_validation_v3.json',v)
if __name__=='__main__':run()
