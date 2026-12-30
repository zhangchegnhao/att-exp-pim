"""Check the strongest claims that do not require inventing a new hardware interface."""
from common02 import *
from workload_adapter import Workload
def occupied(valid,limit):
 require(0<=valid<=limit,'overflow')
def run():
 b=csvf('kv_context_mapping');per=defaultdict(list)
 for r in b:per[r['case'],int(r['layer_id']),int(r['stack_id']),int(r['slice_id'])].append(r)
 w=Workload(FINAL,SRCGPU);gates=[];graphs={}
 for (case,l,st,sl),rs in sorted(per.items()):
  if (case,l) not in graphs:
   nodes=w.build_layer_task_graph(case+'-00',1,l)['nodes'];ops=[r['op'] for r in nodes]
   assert ops.index('GPU_to_ATT')<ops.index('KVAppend')<ops.index('GQA')<ops.index('ATT_to_GPU')
   graphs[case,l]=nodes[ops.index('GQA')]['contexts']
  assert all(r['kv_context_id'] in graphs[case,l] for r in rs)
  demand=Counter(bank for r in rs for bank in json.loads(r['bank_ids']))
  assert len(demand)==8 and max(demand.values())==len(rs)
  per_bank=max(demand.values())*2048
  result_B=16384*len(rs)
  assert reject(occupied,result_B,1024)
  if per_bank>4096:assert reject(occupied,per_bank,4096)
  gates.append(dict(case=case,layer=l,stack=st,slice=sl,contexts=len(rs),retained_replicated_Q_per_worker_B=per_bank,query_rf_B=4096,conditional_Q_shortfall_per_worker_B=max(0,per_bank-4096),full_result_B=result_B,PCH_output_B=1024,full_output_shortfall_B=result_B-1024,rule='if retaining all inputs or outputs across graph barriers with only named stores; no overlap or extra SRAM assumed'))
 write('att_barrier_capacity.csv',gates)
 credits=data('att_credits');rdy=data('att_output_events')
 for ep in {r['epoch'] for r in credits}:
  assert sorted(int(x['cycle']) for x in credits if x['epoch']==ep and x['event']=='CREDIT_FREE')==sorted(int(x['cycle']) for x in rdy if x['epoch']==ep and x['event']=='FINAL_OUTPUT_READY')
 obs=data('return_slot_deadlines')
 def deadline(ack,limit):require(ack<=limit,'late ACK overwrite')
 checks=[]
 for src in ['A3','E2']:
  for name in conf('communication_scenarios.yaml'):
   v=[x for x in obs if x['scenario']==name and x['probe'].startswith(src) and x['next_reuse_ps']]
   assert len(v)==(120 if src=='A3' else 31)
   margins=[]
   for r in v:
    t=int(r['optimistic_ACK_ps']);limit=int(r['next_reuse_ps'])
    deadline(t,limit);assert reject(deadline,limit+1,limit)
    margins.append(limit-t)
   checks.append(dict(scenario=name,path=src,min_extra_delay_budget_ps=min(margins),tested=len(v),one_ps_late_rejected=len(v),scope='next use only. Last uses excluded, no bound on real sink delay'))
 write('consumer_deadline_bounds.csv',checks)
 # Validate GPU space separately from endpoint schedules, including scratch slices, tail and geometry.
 seg=rows(FINAL/'workspace/scratch_segments.csv');extra=table('runtime_extra_segments')
 banks={r['bank_uid']:r for r in jf('stack_resource_registry')['banks']}
 spans=[]
 for case,n in prev('runtime_bank_capacity_validation')['additional'].items():
  groups=[('scratch','all',seg,'scratch_offset_B')]+[('new_normal',sc,extra,'offset') for sc in conf('assumptions.yaml')['capacity']['scenarios']]
  for group,sc,table_in,key in groups:
   parts=sorted([r for r in table_in if r['case']==case and (sc=='all' or r['scenario']==sc)],key=lambda x:int(x[key]))
   off=0
   for r in parts:
    u=r.get('uid') or r['bank'];bank=banks[u];a=int(r['start']);b=int(r['stop'])
    assert bank['kind']=='Normal' and bank['base']<=a<b<=bank['base']+min(bank['limit_offset'].values()) and int(r[key])==off
    off+=b-a
   if group=='new_normal':assert off==n
   for x in table('runtime_memory_lifetime'):
    if x['case']!=case or x['pool'] not in (['new_normal'] if group=='new_normal' else ['scratch','communication']):continue
    a=int(x['offset_B']);b=a+int(x['page_B']);assert a<b<=off,(case,x,off)
    cover=0
    for r in parts:
     lo=int(r[key]);hi=lo+int(r['stop'])-int(r['start']);l=max(lo,a);h=min(hi,b)
     if h>l:
      addr=int(r['start'])+l-lo;assert addr+h-l<=int(r['stop']);cover+=h-l
      spans.append(dict(case=case,scenario=sc,pool=x['pool'],tensor=x['tensor'],bank=r.get('uid') or r['bank'],start=addr,stop=addr+h-l,tensor_offset=l-a,bytes=h-l))
    assert cover==b-a
 write('normal_tensor_address_bindings.csv',spans)
 save('resource_boundary_tests.json',dict(status='PASS',scope='negative evidence checked, no physical approval',graph_layer_checks=len(graphs),active_slice_checks=len(gates),replicated_Q_overflow=sum(r['conditional_Q_shortfall_per_worker_B']>0 for r in gates),full_result_overflow=len(gates),late_ACK_rejections=sum(x['one_ps_late_rejected'] for x in checks),GPU_spans=len(spans)))
if __name__=='__main__':run()
