from cutil import *
def run():
 cfg=conf('assumptions.yaml');registry=jf('stack_resource_registry')['banks'];idx={x['bank_uid']:x for x in registry}
 lifetimes=csvf('runtime_tensor_lifetime_inventory');inv=[];extra={};more=[];maps=[];summary=[]
 q=cfg['queue']['reference'];packet=cfg['wire']['endpoint_B']
 cases=jf('workload_schema')['protocol']['cases'];shape=csvf('graph_shape_counts')
 for case,(b,l) in cases.items():
  for ph in ['Prefill','Decode']:
   tag=case+'_'+ph;n=b*l if ph=='Prefill' else b
   mx=max(int(x['m']) for x in shape if x['case']==case and x['phase']==ph and x['op']=='ColdInputCast')
   # Disjoint, conservative allocation for the new GPU buffers. Index workspace is a stress envelope.
   extra[tag]=0
   for name,sz,begin,end in [('FP16 KV or QKV packet source',n*(2048 if ph=='Prefill' else 10240),2,4),('cold FP16 contiguous',4096*mx,6,7),('BF16 router weights',n*8*2,5,9),('int64 one-hot proxy',n*8*128*8,5,6),('GPU credit descriptors',q*64,6,8),('FP32 ATT return',b*16384 if ph=='Decode' else 0,2,4)]:
    if not sz:continue
    size=align(sz,16384)
    more.append(dict(case=tag,tensor=name,logical_B=sz,page_B=size,begin=begin,end_exclusive=end,pool='new_normal',offset_B=extra[tag]))
    extra[tag]+=size
   work=[x for x in lifetimes if x['case']==tag]
   for x in work:
    if x['tensor'] in ('send_staging','receive_staging'):assert int(x['logical_B'])>=packet+32
    if x['pool']=='pinned':continue
    for y in work:
     if x==y or y['pool']=='pinned':continue
     if int(x['begin'])<int(y['end_exclusive']) and int(y['begin'])<int(x['end_exclusive']):
      assert int(x['offset_B'])+int(x['page_B'])<=int(y['offset_B']) or int(y['offset_B'])+int(y['page_B'])<=int(x['offset_B'])
   inv.append(dict(case=tag,domain='Normal',buffer='GPU conversion + descriptors + index envelope',required_B=extra[tag],allocation='dedicated contiguous logical pages, scatter to free banks',grade='ARCHITECTURAL_ASSUMPTION'))
 for r in lifetimes:
  inv.append(dict(case=r['case'],domain='Normal',buffer=r['tensor'],required_B=r['page_B'],allocation=r['pool'],grade='FINAL reservation'))
 for kind in ('att','exp'):
  for x in rows(Z/(kind+'_die_resource_breakdown.csv')):
   if int(x['die_storage_B']):inv.append(dict(case='all',domain=kind.upper(),buffer=x['component'],required_B=x['die_storage_B'],allocation='existing per die',grade='1B architectural model'))
 for c in j('kv_lifecycle_validation')['cases']:
  inv.append(dict(case=c['batch'],domain='ATT',buffer='active descriptor peak',required_B=c['descriptor_peak_B'],allocation='within 131072 per slice',grade='DERIVED'))
 for depth in cfg['queue']['sweep']:
  # Preserve input and output until the native window has drained. No implicit SRAM extension.
  need=depth*(4096+8192+cfg['queue']['description_B'])
  inv.append(dict(case=f'depth {depth}',domain='EXP',buffer='endpoint window input + FP32 output + descriptor reservation',required_B=need,allocation='per active slice',available_B=8448,unfunded_B=max(0,need-8448),grade='SENSITIVITY_ONLY'))
 inv.extend([dict(case='all',domain='ATT',buffer='one streaming fragment, consume in order',required_B=packet,allocation='per slice, no full-message reassembly copy',grade='MISSING backing store'),dict(case='all',domain='Normal',buffer='library internals',allocation='separate pressure sweep',grade='MISSING')])
 write('runtime_buffer_inventory.csv',inv)
 write('runtime_memory_lifetime.csv',lifetimes+more+[dict(case='all',tensor=k,pool=d,begin=a,end_exclusive=b,logical_B=n) for k,d,a,b,n in [('KV reservation','ATT','prefill','post sampling 15','per bank map'),('VTB','ATT','append','switch',65536),('EXP endpoint window','EXP','credit','ACK',q*12352),('ECG and FIFO','EXP','admission','drain','1B per worker'),('fragment reassembly','ATT','accept','consume',packet)]])
 alloc=Counter();agg=defaultdict(Counter);count=0;bank_high=defaultdict(int)
 with (FINAL/'bank_capacity_validation.csv').open() as f,(Q/'runtime_bank_watermarks.csv').open('w',newline='') as out:
  wr=csv.writer(out);wr.writerow('scenario case uid kind usable_B final_B additional_B high_B remaining_B tail_B'.split())
  for r in csv.DictReader(f):
   uid=r['uid'];reg=idx[uid];kind=reg['kind'];tag=r['case'];sc=r['scenario'];s=sc,tag
   cap,old,md=map(int,[r['usable_B'],r['occupied_B'],r['metadata_B']]);assert cap==reg['limit_offset'][sc] and old<=cap
   add=0
   if kind=='Normal' and extra[tag]>alloc[s] and md+32<=16384:
    add=min((cap-old)//16384*16384,extra[tag]-alloc[s])
    if add:
     start=reg['base']+old;assert not start%16384
     maps.append(dict(scenario=sc,case=tag,bank=uid,offset=alloc[s],start=start,stop=start+add,tail=reg['base']+cap+md,metadata_B=32))
     md+=32;alloc[s]+=add
   high=old+add;assert high<=cap and md<=16384;count+=1
   wr.writerow([sc,tag,uid,kind,cap,old,add,high,cap-high,md])
   for level,key in [('slice','SL'+str(reg['slice_id'])),('die','D'+str(reg['die_id'])),('domain',kind)]:
    name=f"S{reg['stack_id']}."+key if level!='domain' else key
    agg[sc,tag,kind,level,name].update(dict(usable_B=cap,high_B=high,extra_B=add,remaining_B=cap-high,tail_B=md))
 assert count==221184 and len(alloc)==36 and all(v==extra[t] for (_,t),v in alloc.items())
 write('runtime_extra_segments.csv',maps)
 high=[dict(scenario=sc,case=t,kind=k,level=l,uid=id,**a) for (sc,t,k,l,id),a in sorted(agg.items())]
 assert len(high)==36*(384+48+3)
 write('runtime_buffer_high_watermark.csv',high)
 for r in high:
  if r['level']!='domain':continue
  for pressure in (cfg['capacity']['additional_pressure_B'] if r['case']=='K6_Prefill' and r['kind']=='Normal' else [0]):
   margin=r['remaining_B']-pressure
   summary.append(dict(**r,pressure_B=pressure,margin_B=margin,status='PASS' if margin>=0 else 'FAIL',scope='aggregate stress only' if pressure else 'physical reservations'))
 write('runtime_capacity_scenarios.csv',summary)
 save('runtime_bank_capacity_validation.json',dict(status='PASS',scope='physical DRAM page reservations and original tails only',bank_checks=count,additional=extra,conservative_gpu='aggregate sensitivity, unknown library peaks',endpoint_storage='BLOCKED',EXP_window_B=q*12352,EXP_existing_B=8448,EXP_unfunded_B=q*12352-8448,ATT_staging_B=packet,ATT_backing='NOT_VALIDATED',reference=[x for x in summary if x['case']=='K6_Prefill' and x['scenario']=='reference']))
if __name__=='__main__':run()
