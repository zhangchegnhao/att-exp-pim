from util_final import *
ws=R/'workspace'
for a,b in [('tensor_lifetime_inventory','runtime_tensor_lifetime_inventory'),('updated_runtime_workspace_budget','updated_workspace_budget')]:
 assert sha(ws/(a+'.csv'))==sha(H/(a+'.csv'))
 link('workspace/'+a+'.csv',b+'.csv')
assert sha(ws/'scratch_segments.csv')==sha(H/'scratch_segments.csv')
bgt={r['case']:r for r in rows(R/'updated_workspace_budget.csv')}
plain=rows(D/'gpu_workspace_measurements.csv');assert [x for x in plain if x['hook']=='False']==rows(D/'runtime_memory_peak_report.csv')
hooks={(x['case'],x['phase']):x for x in rows(D/'hook_memory_overhead.csv')}
obs=[];stress=[]
for x in plain:
 if x['hook']!='False':continue
 c=x['case'];ph=x['phase'];tag=c+'_'+ph.title();r=bgt[tag]
 hook=next(z for z in plain if z['hook']=='True' and z['batch_id']==x['batch_id'] and z['phase']==ph)
 resident,kv,peak,reserved=[int(x[k]) for k in ('model_resident_allocated','kv_bytes','phase_peak_allocated','phase_peak_reserved')]
 dh=int(hooks[c,ph]['hook_minus_plain_peak_B'])
 assert int(hook['phase_peak_allocated'])-peak==dh and kv==int(x['B'])*(int(x['L'])+15*(ph=='DECODE'))*48*2048
 gap=reserved-peak;diff=peak-resident-kv
 obs.append(dict(**x,model_weight_B=61064245248,peak_less_resident_and_final_KV_B=diff,reserved_peak_gap_B=gap,hook_peak_delta_B=dh,hook_observed=hook['observed_tensors'],library_isolated_B=None))
 free=int(r['free_B'])
 for desc,v in [('declared',0),('reserved_gap',gap),('residual_plus_gap',max(0,diff)+gap),('limit',free),('one_page_over',free+16384),('full_logits',max(0,int(x['B'])*int(x['L'])*(151936+2048)*2-int(r['additional_B'])) if ph=='PREFILL' else 0)]:
  if desc=='full_logits' and ph!='PREFILL':continue
  v=(v+16383)//16384*16384
  stress.append(dict(case=tag,scenario=desc,extra_assumption_B=v,margin_B=free-v,status='REJECTED' if v>free else 'FIT_AGGREGATE_ONLY',grade='SENSITIVITY_ONLY'))
assert len(obs)==12
write('gpu_workspace_evidence_import.csv',obs);write('workspace_capacity_sensitivity.csv',stress)
scratch=rows(ws/'scratch_segments.csv');by={(x['case'],x['uid']):x for x in scratch}
assert len(by)==len(scratch)
registry=read(R/'stack_resource_registry.json')['banks']
idx={x['bank_uid']:x for x in registry}
physical=rows(R/'physical_address_mapping.csv')
for x in scratch:
 a=int(x['start']);b=int(x['stop']);r=registry[a>>24]
 assert b-a==int(x['bytes']) and a%16384==b%16384==0 and r['bank_uid']==x['uid']
 physical.append(dict(case=x['case'],object_id='workspace.scratch',layer_id=-1,expert_id='',role='SCRATCH',tensor_offset_B=x['scratch_offset_B'],start=a,stop=b,payload_B=b-a,allocated_B=b-a,padding_B=0,**{k:r[k] for k in r if k in physical[0]},row_id_override=''))
 physical[-1].pop('row_id_override');physical[-1]['row_id']=(a>>10)&16383
write('system_address_map.csv',physical)
agg=defaultdict(Counter);total=0;minimum=Counter();bankfile=R/'bank_capacity_validation.csv'
with bankfile.open('w',newline='') as fp,open(R/'per_bank_capacity_report.csv') as f:
 for x in csv.DictReader(f):
  uid=x['uid'];reg=idx[uid];st=reg['stack_id'];die=reg['die_id'];sl=reg['slice_id']
  for ph in ['Prefill','Decode']:
   tag=x['case']+'_'+ph;y=by.get((tag,uid))
   u,a,md=[int(x[k]) for k in ('usable_B','allocated_B','metadata_B')];extra=0
   if y:
    assert reg['kind']=='Normal' and int(y['start'])==reg['base']+a and int(y['metadata_address'])==reg['base']+u+md
    extra=int(y['bytes']);md+=32
   assert a+extra<=u and md<=16384
   v=dict(usable_B=u,static_B=a,scratch_B=extra,occupied_B=a+extra,remaining_B=u-a-extra,metadata_B=md)
   rec=dict(scenario=x['scenario'],case=tag,kind=x['kind'],uid=uid,**v)
   if not total:w=csv.DictWriter(fp,rec);w.writeheader()
   w.writerow(rec);total+=1
   for kind,name,domain in [('stack',f'S{st}','ALL'),('die',f'S{st}.D{die}',x['kind']),('slice',f'S{st}.SL{sl}',x['kind']),('domain',x['kind'],x['kind'])]:agg[kind,x['scenario'],tag,name,domain].update(v)
assert total==6144*36
for kind,n in [('die',48),('stack',6),('slice',384),('domain',3)]:
 rr=[dict(scenario=s,case=t,uid=i,domain=k,**v) for (scope,s,t,i,k),v in agg.items() if scope==kind];assert len(rr)==n*36
 if kind=='domain':
  for x in rr:
   if x['domain']=='Normal':assert x['remaining_B']==int(bgt[x['case']]['free_B'])
 write(kind+'_capacity_validation.csv',rr)
save('updated_capacity_validation.json',dict(status='PASS',scope='static + B3 conditional reservations',bank_checks=total,scenarios=3,phase_cases=12,weights=read(R/'model_parameter_validation.json'),address=read(R/'address_alias_validation.json'),selection='ALL + one K for KV + one matching K_phase scratch, metadata separately in reserved tails',ECGs='per_ecg_capacity_report.csv',min_normal_free_B=min(int(x['free_B']) for x in bgt.values())))
save('runtime_capacity_validation.json',dict(status='CONDITIONAL_GO',independent_library_peak='NOT_VALIDATED',evidence='two separate peaks and final KV, not time-aligned. Hook visibility only. Stress additions may overlap baseline.',full_logits_negative=read(ws/'updated_capacity_validation.json')['full_logits_negative'],normal_B=51489275904,conditional_margin_B=int(bgt['K6_Prefill']['free_B'])))
