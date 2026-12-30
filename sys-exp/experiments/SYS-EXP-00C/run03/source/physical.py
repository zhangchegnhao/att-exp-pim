from contract import *
def build():
 spec={};ports=[];manifest=[];banks=jf('stack_resource_registry')['banks']
 assert len(banks)==6144
 cfg=conf('assumptions.yaml')
 cfg.update(physical='run03 peripheral candidate',reference='strict blocking, three B3 sensitivities',fast=dict(exact='local only',approximate='see validation_plan.yaml'))
 cfg['queue']['basis']='one active transaction including result ACK'
 cfg['wire'].update(basis='dedicated Slice peripheral',candidate_payload_B={k:512 for k in 'BCDE'},physical_credit=1,endpoint_B=512)
 cfg['GPU']['missing']='exploratory grid only'
 save('assumptions.yaml',cfg)
 for kind,(rx,tx) in SIZE.items():
  total=rx+tx+4096
  spec[kind]=dict(kind=kind,location='per_'+kind.lower()+'_slice',active_credits=1,rx_buffer_bytes=rx,tx_buffer_bytes=tx,control_budget_bytes=4096,control_used_B=CTRL,control_unused_B=4096-CTRL,total_sram_bytes=total,clock_ps=CLK[kind],width_B=32,fragment_B=512,segments=32,producer_B=tx//32,grade='CANDIDATE',control=CONTROL)
  if kind=='EXP':spec[kind].update(input_buffer_bytes=rx,output_buffer_bytes=tx,active_row_credits=1)
  else:spec[kind].update(active_context_credits=1)
  save(kind.lower()+'_endpoint_v3_spec.yaml',spec[kind]);bind=[]
  for b in banks[::16]:
   if b['kind']!=kind:continue
   v={k:b[k] for k in ('stack_id','die_id','slice_id','kind','base','controller_id','command_bus_id','data_bus_id','tsv_group_id')}
   name='S%d.D%d.Slice%d'%(b['stack_id'],b['die_id'],b['slice_id'])
   manifest.append(dict(**v,uid=name,sram_space='EP/'+name,bytes=total))
   u=0
   for k,n in dict(rx=rx,tx=tx,**CONTROL,reserved=4096-CTRL).items():
    port=k if k in ('rx','tx','producer_latches') else 'control'
    bind.append(dict(**v,uid=name,region=k,local_start=u,stop_exclusive=u+n,size_B=n,port=port));u+=n
   assert u==total
   for k,owner,cycles in [('rx','wire stage → RX then PU',rx//32),('tx','producer → TX then wire stage',tx//32),('control','ordered wire DMA and descriptor FSM',50),('producer_latches','original output callback then TX',2*(tx//32)//32)]:
    ports.append(dict(uid=name,port=k,width_B=32,ports='1RW',owner=owner,cycle_ps=CLK[kind],cycles=cycles,unit='per direction at full capacity' if k in ('rx','tx') else 'per wire fragment incl RX/TX service' if k=='control' else 'per segment',arbitration='serial FCFS, nonpreemptive'))
  write(kind.lower()+'_endpoint_buffer_binding.csv',bind)
 assert Counter(x['kind'] for x in manifest)=={'ATT':96,'EXP':96} and len(set(x['uid'] for x in manifest))==192
 assert sum(x['bytes'] for x in manifest)==5111808
 save('pim_endpoint_resource_manifest.json',dict(spec=spec,endpoints=manifest,address='EP/uid + local byte, independent of 34-bit DRAM. base is routing selector only',extra_SRAM_B=5111808))
 write('endpoint_port_ownership.csv',ports)
 save('endpoint_interface_state_machine.json',dict(normal=['FREE','RX','FULL','LOCAL','OUTPUT','RETURN','WAIT_ACK','FREE'],page=['FREE','RX','FULL','LOCAL','VISIBLE','FREE'],checks=['monotone uid','exact next RX offset','descriptor complete','32 unique TX segments','return offset','GPU destination and uid match'],wait='one credit until receiver ACK. Partial writes not visible. Bad input rejected before retirement.'))
 rates={};cost=[];new=[];die=[];limits={}
 for p in rows(Z/'area_model_parameters.csv'):
  sc=p['scenario'];density=float(p['density_B_per_die_area'])
  ge,port,wire={'conservative':(64000,.30,.30),'reference':(32000,.20,.20),'optimistic':(16000,.10,.10)}[sc]
  for kind in ('Normal','ATT','EXP'):
   old=read(Z/'die_capacity_model.json')[sc][kind]
   size=0 if kind=='Normal' else spec[kind]['total_sram_bytes']
   sr=area(size)[sc];logic=(ge*8 if size else 0)*float(p['gate_cell_ratio'])/(8*float(p['logic_occupancy'])*density)
   inc=(sr*(1+port)+logic)*(1+wire);base=old['added_fraction'];frac=inc+base
   if size:cost.append(dict(scenario=sc,kind=kind,slice_B=size,die_B=size*8,sram_fraction=sr,port_markup=port,port_fraction=sr*port,assumed_GE_per_slice=ge,logic_fraction=logic,wire_markup=wire,wire_fraction=inc*wire/(1+wire),total_increment=inc,grade='SENSITIVITY_ONLY'))
   die.append(dict(scenario=sc,kind=kind,old_fraction=base,increment=inc,total_fraction=frac,array_fraction=float(p['array_fraction']),remaining_array_fraction=float(p['array_fraction'])-frac))
   n=16384-math.ceil(frac*density/131072);limit=n//16*16384-16384
   assert 0<limit<=old['usable_per_bank_B']
   limits[sc,kind]=limit
   new.append(dict(scenario=sc,kind=kind,old_rows=old['rows_per_bank'],rows=n,loss_B=(16384-n)*131072,bank_effective_B=n*1024,bank_usable_B=limit,tail_B=16384,die_usable_B=limit*128,system_usable_B=limit*128*(24 if not size else 12),slots_per_ECG=limit//2359296 if kind=='EXP' else '',KV_pages_per_bank=limit//16384 if kind=='ATT' else ''))
 write('endpoint_incremental_area_model.csv',cost);write('updated_die_area_budget.csv',die);write('updated_dram_capacity_model.csv',new)
 bs={b['bank_uid']:b for b in banks}
 seen=set();maxoff=Counter()
 def check(uid,k,a,b):
  bank=bs[uid];assert bank['kind']==k and bank['base']<=a<b<=bank['base']+min(limits[s,k] for s in LINK)
  maxoff[k]=max(maxoff[k],b-bank['base'])
 cold=csvf('cold_expert_placement')
 for r in cold:
  i=int(r['slot']);uid=r['ecg_uid'];assert (uid,i) not in seen;seen.add((uid,i))
  for bank,*abc in zip(*[json.loads(r[k]) for k in ('bank_ids','gate_weight_addresses','up_weight_addresses','down_weight_addresses')],strict=True):
   assert bank.startswith(uid+'.') and abc==[bs[bank]['base']+2359296*i+j*786432 for j in range(3)]
   check(bank,'EXP',abc[0],abc[-1]+786432)
 assert len(seen)==1536
 ecg=csvf('per_ecg_capacity_report')
 for r in ecg:assert int(r['slots_used'])<=limits[r['scenario'],'EXP']//2359296
 save('updated_ecg_slot_validation.json',dict(status='PASS',experts=len(seen),checks=len(ecg),max_used=max(int(r['slots_used']) for r in ecg),slot_B_per_bank=2359296,slots={s:limits[s,'EXP']//2359296 for s in LINK}))
 kv=csvf('kv_cache_mapping')
 for r in kv:check(r['bank_uid'],'ATT',int(r['start']),int(r['stop']))
 segs=rows(A2/'normal_tensor_address_bindings.csv');cover=Counter()
 for r in segs:
  check(r['bank'],'Normal',int(r['start']),int(r['stop']))
  key=r['case'],r['scenario'],r['tensor']
  assert cover[key]==int(r['tensor_offset']);cover[key]+=int(r['bytes'])
 for r in table('runtime_memory_lifetime'):
  if r['pool'] in ('pinned','ATT','EXP'):continue
  for s in LINK if r['pool']=='new_normal' else ['all']:assert cover[r['case'],s,r['tensor']]==int(r['page_B'])
 checkcounts={};budget=Counter();used=Counter();high=Counter()
 for path,col in [(FINAL/'bank_capacity_validation.csv','occupied_B'),(A1/'runtime_bank_watermarks.csv','high_B')]:
  with path.open() as fp:
   for n,r in enumerate(csv.DictReader(fp),1):
    sc,case,k=r['scenario'],r['case'],r['kind'];v=int(r[col]);cap=limits[sc,k]
    assert v<=cap and bs[r['uid']]['kind']==k and int(r.get('tail_B',r.get('metadata_B',0)))<=16384
    if col=='high_B':
     key=sc,case,k;budget[key]+=cap;used[key]+=v;high[key]=max(high[key],v)
  checkcounts[path.name]=n;assert n==221184
 cases=[dict(scenario=s,case=c,kind=k,limit_B=budget[s,c,k],used_B=v,free_B=budget[s,c,k]-v,bank_peak_B=high[s,c,k],bank_limit_B=limits[s,k]) for (s,c,k),v in used.items()]
 write('endpoint_capacity_scenarios.csv',cases)
 normal=min(r['free_B'] for r in cases if r['kind']=='Normal')
 stress=[normal-i for i in cfg['capacity']['additional_pressure_B']];assert min(stress)>=0
 save('updated_physical_mapping_validation.json',dict(status='PASS',changed_addresses=0,checked_matrix_spans=len(cold)*12,kv_ranges=len(kv),normal_segments=len(segs),max_exclusive_offsets=maxoff,immutable={str(p):sha(p) for p in [FINAL/'cold_expert_placement.csv',FINAL/'kv_cache_mapping.csv',FINAL/'hot_cold_classification.csv',A2/'normal_tensor_address_bindings.csv',Path('expert_die_sim/placement.py')]}))
 save('runtime_capacity_validation_v3.json',dict(status='PASS',bank_checks=checkcounts,normal_min_free_B=normal,normal_global_pressure_remaining_B=stress,endpoint_total_B=5111808,scope='fixed die proxy, same E3 and Normal offsets, pressure only aggregate',binding_count=len(cover)))
if __name__=='__main__':build()
