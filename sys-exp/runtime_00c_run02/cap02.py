from common02 import *
def run():
 reg={r['bank_uid']:r for r in jf('stack_resource_registry')['banks']}
 adds={(r['scenario'],r['case'],r['bank']):r for r in table('runtime_extra_segments')}
 ag=defaultdict(Counter);n=0;seen=set()
 with open(A1/'runtime_bank_watermarks.csv') as f,open(FINAL/'bank_capacity_validation.csv') as g:
  for r,x in zip(csv.DictReader(f),csv.DictReader(g),strict=True):
   assert all(r[k]==x[k] for k in ['scenario','case','kind','uid','usable_B'])
   sc,t,k,u=[r[z] for z in ('scenario','case','kind','uid')];p=reg[u];s=sc,t,u
   assert s not in seen;seen.add(s)
   cap,old,a,h,tail=[int(r[z]) for z in ('usable_B','final_B','additional_B','high_B','tail_B')]
   assert cap==p['limit_offset'][sc] and old==int(x['occupied_B']) and old+a==h<=cap and tail==int(x['metadata_B'])+32*bool(a)<=16384
   if a:
    seg=adds.pop(s);assert k=='Normal' and int(seg['start'])==p['base']+old and int(seg['stop'])==p['base']+h and int(seg['tail'])==p['base']+cap+tail-32
   st='S'+str(p['stack_id'])
   levels=[('stack',st),('die',st+'.D'+str(p['die_id'])),('slice',st+'.SL'+str(p['slice_id'])),('domain',k)]
   if k=='EXP':levels.append(('ecg',u.rsplit('.',1)[0]))
   for level,name in levels:
    ag[sc,t,k,level,name].update(dict(usable_B=cap,high_B=h,extra_B=a,remaining_B=cap-h,tail_B=tail,banks=1))
   n+=1
 assert not adds and n==len(seen)==221184
 mapping={r['ecg']:r['workers'].split() for r in rows(Z/'ecg_physical_mapping.csv')}
 ecgs=csvf('per_ecg_capacity_report')
 for r in ecgs:
  uid=r['uid'];assert [x.replace('S0.',uid[:3]) for x in mapping['S0.'+uid[3:]]]==[uid+'.B'+str(i) for i in range(4)]
  for ph in ['Prefill','Decode']:
   a=ag[r['scenario'],r['case']+'_'+ph,'EXP','ecg',uid]
   assert a['banks']==4 and a['high_B']==int(r['allocated_B'])<=a['usable_B']==int(r['usable_B']) and int(r['slots_used'])<=int(r['slots_limit'])
 assert len(ecgs)==6912
 for x in table('runtime_buffer_high_watermark'):
  a=ag[tuple(x[k] for k in ('scenario','case','kind','level','uid'))]
  assert all(int(x[k])==v for k,v in a.items() if k!='banks')
 hw=[dict(scenario=sc,case=t,kind=k,level=l,uid=u,**a) for (sc,t,k,l,u),a in sorted(ag.items())]
 write('runtime_buffer_high_watermark_v2.csv',hw)
 inv=[x for x in table('runtime_buffer_inventory') if not x['case'].startswith('depth') and not x['grade'].startswith('MISSING backing')]
 for kind,name,nbytes,alloc in [('EXP','E2 payload + task + header',608,'inside 2 x 512 BG0 conditional'),('ATT','A1 line + control',64,'direct KV proposed'),('ATT','A2 Q group + control',2080,'RF target proposed'),('ATT','A3 head + control',544,'output.0 handoff proposed'),('host','UIDs, histories, ready sets','','software only, excluded')]:
  inv.append(dict(case='all',domain=kind,buffer=name,required_B=nbytes,allocation=alloc,grade='UNBOUND' if kind!='host' else 'EXCLUDED'))
 life=table('runtime_memory_lifetime')
 for t,add in prev('runtime_bank_capacity_validation')['additional'].items():
  v=[x for x in life if x['case']==t]
  size={x['tensor']:int(x['page_B']) for x in v}
  assert sum(int(x['page_B']) for x in v if x['pool']=='new_normal')==add
  for x in v:
   if x['pool']=='pinned':continue
   for y in v:
    if x is y or y['pool']=='pinned' or ((x['pool']=='new_normal')!=(y['pool']=='new_normal')):continue
    if int(x['begin'])<int(y['end_exclusive']) and int(y['begin'])<int(x['end_exclusive']):
     assert any(int(a['offset_B'])+int(a['page_B'])<=int(b['offset_B']) for a,b in [(x,y),(y,x)])
  assert size['send_staging']>=2080 and size['receive_staging']>=544 and size['GPU credit descriptors']>=128
  B,L=jf('workload_schema')['protocol']['cases'][t[:2]];T=B*(L if 'Prefill' in t else 1)
  assert size['permutation_pair']>=128*T and size['scatter_FP32']>=8*8192*T and size['FP16 KV or QKV packet source']>=T*(2048 if 'Prefill' in t else 10240)
  if 'Decode' in t:assert size['FP32 ATT return']>=16384*B
  for key,used in [('send_staging',2080),('receive_staging',544),('GPU credit descriptors',128),('permutation_pair',128*T),('scatter_FP32',8*8192*T)]:
   inv.append(dict(case=t,domain='Normal',buffer=key,required_B=used,available_B=size[key],allocation='subset of existing allocation, no addition',grade='CHECKED_BOUND'))
 write('runtime_buffer_inventory_v2.csv',inv)
 pressure=conf('assumptions.yaml')['capacity']['additional_pressure_B']
 margin=ag['reference','K6_Prefill','Normal','domain','Normal']['remaining_B']
 assert margin==1730101248 and margin-max(pressure)==561512448
 save('runtime_capacity_validation_v2.json',dict(DRAM='PASS',total='BLOCKED',bank_checks=n,scenarios=3,cases=12,level_checks=Counter(x['level'] for x in hw),normal_remaining_B=margin,aggregate_pressure_margin_B=margin-max(pressure),GPU_library_peak='unknown',new_DRAM_B=0,added_SRAM_B=0,source='run01 runtime_bank_watermarks + runtime_extra_segments + runtime_memory_lifetime checked against FINAL. Two GPU descriptors incl. retry, direct scatter, no host space counted.'))
 save('endpoint_capacity_closure.json',dict(EXP=j('exp_endpoint_capacity_validation')['decision'],ATT=j('att_endpoint_capacity_validation')['decision'],decision='NO_GO',DRAM_independent=True))
if __name__=='__main__':run()
