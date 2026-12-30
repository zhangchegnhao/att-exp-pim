from model3 import *
import gzip,gc
GRADE='EXPLORATORY_CONDITIONAL_MODEL_RESULT'
class System:
 def __init__(self):
  for check in ['functional_execution_validation_v3','runtime_capacity_validation_v3','gpu_sensitivity_validation','att_endpoint_capacity_validation_v3','exp_endpoint_capacity_validation_v3']:
   assert j(check)['status']=='PASS'
  assert j('fast_system_mode_readiness')['passed'] and j('runtime_capacity_validation_v3')['scratch_ranges']>0
  self.batches={x['batch']:x for x in data('functional_batches_v3')}
  self.gpu=data('gpu_latency_resolution_report');self.params={x['parameter']:x for x in data('gpu_missing_shape_parameter_mapping')}
  self.f=j('state_aware_fit');self.kv={(r['kv_context_id'],int(r['kv_head']),int(r['block_first'])):int(r['start']) for r in csvf('kv_cache_mapping')}
  self.context={r['kv_context_id']:(int(r['stack_id']),int(r['slice_id'])) for r in csvf('kv_context_mapping')}
  self.pos={(int(r['layer_id']),int(r['expert_id'])):tuple(int(r[k]) for k in ('stack_id','slice_id','ecg_id','slot')) for r in csvf('cold_expert_placement')}
  self.hw=data('att_endpoint_high_watermark_v3')+data('exp_endpoint_high_watermark_v3')
 def run(self,b,grid='u10_b200',link='reference',single=False,sweep=False):
  t0=time.perf_counter();clock=Clock();state=State(self.f,link);tot=Counter();steps=Counter();stacks=defaultdict(Counter)
  ref=self.batches[b];path=Q/(b+'_ordered.csv');assert sha(path)==ref['trace_sha256']
  main=not single and not sweep
  name='layer' if single else b
  if main or single:
   fp=gzip.GzipFile(str(Q/(name+'_intervals.csv.gz')),'wb',compresslevel=1,mtime=0)
   fp.write(b'event,step,node,layer,op,st,sl,ordinal,begin_ps,core_start_ps,core_end_ps,finish_ps,wire_in_ps,wire_out_ps,rx_ps,tx_ps,local_copy_ps,local_busy_ps,CA_busy_ps,bytes,ACT,PRE,REF,refresh_wait_ps,tx_busy_cycles,bank_end,row_end,phase,hit,conflict,stall_bank_cycles\n')
  else:fp=None
  def event(op,st,sl,i,**args):
   begin=clock.now
   z=state.transact(begin,op,st,sl,**args)
   duration=z['finish']-begin;clock.issue(op,'S'+str(st),duration,l,s)
   assert clock.now==z['finish'] and duration==z['core']+z['net']+z['rx']+z['tx']+z['copy']+z['alignment']
   steps[s]+=duration
   tot[op]+=z['core'];tot['wire']+=z['net'];tot['endpoint']+=z['rx']+z['tx']+z['copy'];tot['align']+=z['alignment'];tot['credit_hold']+=duration
   tot[op+'_B']+=z['internal_B'];tot[op+'_count']+=1
   tot['fragments']+=dict(EXP=24,ATT=52,PAGE=32)[op]
   for k in ('command_busy_ps','local_busy_ps','ACT','PRE','refresh','tx_busy_cycles','refresh_wait_ps','stall_bank_cycles','queue_ps','tx_wait_cycles'):tot[k]+=z[k]
   u=stacks[st,sl];u['tx_ps']+=z['tx_busy_cycles']*CLK['EXP' if op=='EXP' else 'ATT']
   u['core_ps']+=z['core'];u['wire_ps']+=z['net'];u['credit_ps']+=duration;u['transactions']+=1;u['CA_ps']+=z['command_busy_ps'];u['S0_or_L32_ps']+=z['local_busy_ps']
   if fp:
    v=[clock.parent,s,node,l,op,st,sl,i,begin]+[z[k] for k in ('start','end','finish','in_ps','out_ps','rx','tx','copy','local_busy_ps','command_busy_ps','internal_B','ACT','PRE','refresh','refresh_wait_ps','tx_busy_cycles','last_bank','terminal_row','phase','hit','conflict','stall_bank_cycles')]
    fp.write((','.join(map(str,v))+'\n').encode())
  with path.open() as f:
   for row in csv.reader(f):
    s,node,l=map(int,row[:3]);op=row[3]
    if single and (l!=0 or s>1):continue
    if op=='GPU':
     x=self.gpu[int(row[4])];assert row[5]==x['operator']
     src=x['status'] if x['unit_ns'] else 'SCAN'
     duration=round(1000*float(x['unit_ns'] or self.params[x['parameter']][grid]))
     assert duration>0
     start=clock.now;clock.issue(row[5],'GPU',duration,l,s)
     steps[s]+=duration;tot['GPU']+=duration;tot[src]+=duration;tot[src+'_count']+=1;tot['gpu_ops']+=1
     if fp:fp.write((f'{clock.parent},{s},{node},{l},{row[5]},GPU,,0,{start},{start},{start+duration},{start+duration}'+','*19+'\n').encode())
    elif op=='EXP':
     st,sl,g,slot,n,ex=map(int,row[4:]);assert self.pos[l,ex]==(st,sl,g,slot)
     for i in range(n):event(op,st,sl,i,g=g,slot=slot)
    else:
     st,sl,u,L=map(int,row[4:8]);cid=row[8]
     assert self.context[cid]==(st,sl)
     if op=='PAGE':
      assert not s and cid not in state.live
      for h in range(4):
       for k in range(L//32):
        addr=self.kv[cid,h,k%2]+k//2*16384
        event(op,st,sl,4*k+h,L=L,addr=addr,cid=cid)
      assert state.live[cid]==L
     else:
      assert s and op=='ATT'
      k=(L-1)//32
      event(op,st,sl,u,L=L,addr=self.kv[cid,3,k%2]+k//2*16384,cid=cid)
  if fp:fp.close()
  assert clock.check() and clock.now==sum(steps.values())==sum(tot[k] for k in ['GPU','EXP','PAGE','ATT','wire','endpoint','align'])
  assert not state.pending and state.vtb==0 and len(steps)==(2 if single else 16)
  B=len(state.live)//(1 if single else 48);assert B in [1,4,8]
  assert all(n in ([513,2049] if single else [527,2063]) for n in state.live.values());state.live.clear()
  if not single:
   assert tot['gpu_ops']==int(ref['GPU']) and tot['EXP_count']==int(ref['cold']) and tot['fragments']==int(ref['fragments'])
   assert tot['ATT_count']==720*B and tot['PAGE_B']==int(ref['B'])-tot['ATT_count']*10240
  info=dict(batch=b,grade=GRADE,gpu_grid=grid,B3=link)
  r=dict(**info,requests=B,events=len(clock.e.events),total_ps=clock.now,**tot)
  if main:
   write(b+'_slice_resources.csv',[dict(**info,stack=st,sl=sl,**x) for (st,sl),x in stacks.items()])
  if single:
   r.update(layer=0,prefill_ps=steps[0],decode_ps=steps[1],scope='layer only, excludes embedding and LM head')
   return r
  assert all(steps[s]>0 for s in range(16))
  for k in ['rx_B','tx_B','credit_peak','control_reserved_B']:r['max_'+k]=max(int(x[k]) for x in self.hw if x['batch']==b)
  r['endpoint_port_busy_ps']=r['endpoint']+sum(u['tx_ps'] for u in stacks.values())
  result=dict(**info,TTFT_ms=steps[0]/1e9,TPOT_ms=sum(steps[i] for i in range(1,16))/15e9,E2E_ms=clock.now/1e9,generated_tokens_s=B*16*1e12/clock.now,**{f'decode_{i:02d}_ms':steps[i]/1e9 for i in range(1,16)},GPU_ms=tot['GPU']/1e9,ATT_incl_page_ms=(tot['PAGE']+tot['ATT'])/1e9,EXP_ms=tot['EXP']/1e9,communication_ms=tot['wire']/1e9,endpoint_exclusive_ms=tot['endpoint']/1e9,alignment_ms=tot['align']/1e9,queue_wait_ms=tot['queue_ps']/1e9)
  wall=time.perf_counter()-t0
  print(name,grid,link,clock.now,round(wall,3),flush=True)
  return result,r,wall
def run():
 m=System();base=[];res=[];cost=[];sweep=[]
 a=m.run('K1-00',single=True);save('single_layer_timing.json',a)
 for b in sorted(m.batches):
  x,y,t=m.run(b);base.append(x);res.append(y);cost.append(dict(batch=b,wall_s=t,events=y['events']))
  write('baseline_timing_results_v3.csv',base);write('baseline_resource_statistics_v3.csv',res);write('full_simulator_cost.csv',cost)
  gc.collect()
 for key in conf('gpu_exploratory_timing_scenarios.yaml')['grid']:
  for link in (LINK if key=='u10_b200' else ['reference']):
   if key=='u10_b200' and link=='reference':sweep.append(base[0]);continue
   sweep.append(m.run('K1-00',key,link,sweep=True)[0]);gc.collect()
 write('K1_exploratory_sensitivity.csv',sweep)
 scope=[dict(batch=f'K{i}-{k:02d}',status='COMPLETE' if k==0 else 'NOT_RUN',grade=GRADE if k==0 else 'N/A') for i in range(1,7) for k in range(10)]
 write('timing_batch_scope.csv',scope)
 save('full_system_timing_validation_v3.json',dict(status='PASS',grade=GRADE,mode='STATE_AWARE_SYSTEM_MODE',single_layer='single_layer_timing.json',batches=[x['batch'] for x in base],not_run=[r['batch'] for r in scope if r['status']=='NOT_RUN'],K1_scan=len(sweep),totals=dict(events=sum(r['events'] for r in res),rows=sum(r['EXP_count'] for r in res),gpu=sum(r['gpu_ops'] for r in res)),all_events_positive=True,unpriced=0,calibrated=False))
if __name__=='__main__':run()
