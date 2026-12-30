from waves import *
from itertools import groupby
import gzip,io
PIM=['PAGE','ATT','EXP']
cats=['gpu_base','gpu_prefill_attention','gpu_hot','gpu_cast_cold','gpu_combine','PAGE','ATT','EXP','wire','pei','alignment']
def gpuclass(op):return {'SDPA':'gpu_prefill_attention','HotExpert':'gpu_hot','ColdInputCast':'gpu_cast_cold','ExpertReturnCast':'gpu_cast_cold','WeightedCombine':'gpu_combine'}.get(op,'gpu_base')
def get(b,base):
 path=A3/(b+'_intervals.csv.gz') if base=='B0' else Q/(b+'_waves.csv.gz')
 with gzip.open(path,'rt') as f:
  it=csv.reader(f);next(it)
  if base=='B1':
   for r in it:yield r
  else:
   for r in it:
    pim=r[4] in PIM
    yield [r[1],r[3],r[2],r[4],r[5],r[6],'','',r[7],r[0],0,1,r[8],r[8],r[9],r[10],r[11],r[11],int(r[12])+int(r[13]) if pim else 0,sum(map(int,r[14:17])) if pim else 0,(int(r[9])-int(r[8])-int(r[12])-int(r[14])-int(r[16])) if pim else 0,r[19] or 0,r[17] or 0,r[18] or 0,r[23] or 0,r[30] or 0]
def readbatch(b,base,B,one=False):
 ph=defaultdict(Counter);clocks=Counter();slices=defaultdict(Counter);layers=defaultdict(Counter);last=0;ids=Counter();endpoints=Counter();gpu=Counter();intervals=[]
 for r in get(b,base):
  s,l,node=map(int,r[:3]);op=r[3];p='Decode' if s else 'Prefill';z=ph[p];stage=layers[s,l]
  lane,width,origin,grant,t,end,release,finish,wire,pei,gap,n,local,ca,ref,stall=map(int,r[10:])
  key=(s,l,node,op,r[4],r[5]);ids[key]+=1
  if not lane:
   assert last==origin
   longest=0;cost=0;opened=set();front=origin;seq=r[9]
  assert r[9]==seq and last==origin and origin<=grant<=t<end<=release<=finish
  core=end-t;cat=op if op in PIM else gpuclass(op)
  if op in PIM:
   ep=tuple(map(int,r[4:6]));ch=(ep[0],ep[1]//4)
   assert ch not in opened and endpoints[ep]<=grant;opened.add(ch);endpoints[ep]=release
   u=slices[(p,op,*ep)];u['rows']+=1;u['active_ps']+=core;u['credit_ps']+=release-grant;u['local_ps']+=local;u['CA_ps']+=ca
   z['credit_ps']+=release-grant;z['ingress_wait_ps']+=grant-origin;z[op+'_work']+=core;z[op+'_count']+=1;z[op+'_B']+=n
   z[op+'_peak']=max(z[op+'_peak'],width);z['fragments']+=dict(EXP=24,PAGE=32,ATT=52)[op]
   z[op+'_paired_tasks']+=width==2;z[op+'_local']+=local;z[op+'_refresh']+=ref;z[op+'_stall']+=stall
   if op=='EXP':assert n==9437184 and local==294912000
   if base=='B1':
    assert grant==front
    a,rx,c,d,tx,ck=overhead(op,'reference');front+=a+rx+c
    assert wire==a+d and pei==rx+c+tx and t%ck==0
    if lane==width-1:assert front+gap==t
   z['wire']+=wire;z['pei']+=pei;cost+=wire+pei
  else:
   assert width==1 and release==finish==end and not wire+pei+gap
   gpu[s,node,op]=core;z['gpu']+=core
   if op=='WeightedCombine':z['combines']+=1
  longest=max(longest,core)
  if not one and (s in [0,1] and l==0):intervals.append([b,base,s,l,op,r[4],r[5],origin,t,end,finish,width,lane])
  if lane+1==width:
   assert longest+gap+cost==finish-origin
   z['alignment']+=gap;z[cat]+=longest;z['total']+=finish-origin
   stage[cat]+=longest;stage['total']+=finish-origin
   if op in PIM:
    stage[op+'_span']+=finish-origin;z[op+'_span']+=finish-origin
    z[op+'_waves']+=1
    if width==2:z[op+'_paired_span']+=longest
   clocks[s]+=finish-origin;last=finish
 assert sum(clocks.values())==last
 for z in ph.values():assert z['total']==sum(z[c] for c in cats)
 return ph,clocks,slices,layers,ids,gpu,intervals
def process():
 timing=[];cp=[];services=[];idle=[];skew=[];sliceout=[];windows=[];bounds=[];layercheck=[];phaseout=[];timeline=[];dependency=[]
 refs=rows(A3/'baseline_resource_statistics_v3.csv')
 for ix,(r,full,one) in enumerate(zip(refs,j('full_replays'),j('layer_first'),strict=True)):
  b=r['batch'];B=int(r['requests']);assert b==full['batch']==one['batch']
  l0=readbatch(b+'_L0','B1',B,True);assert list(l0[1].values())==one['steps_ps']
  for base in ['B0','B1']:
   a,steps,sl,ly,identity,calls,tl=readbatch(b,base,B);timeline+=tl
   if base=='B0':
    ids=identity;gcalls=calls;initial=a
    assert sum(steps.values())==int(r['total_ps'])
   else:
    assert ids==identity and gcalls==calls and full['steps_ps']==list(steps.values())
   for s in [0,1]:
    layercheck.append(dict(batch=b,step=s,layer=0,baseline=base,full_context_ps=ly[s,0]['total'],isolated_B1_ps=one['steps_ps'][s] if base=='B1' else '',grade=GRADE))
   z=a['Prefill']+a['Decode'];total=z['total'];exp=z['EXP_work'];att=z['PAGE_work']+z['ATT_work']
   assert z['fragments']==int(r['fragments']) and z['combines']==768 and z['EXP_count']==int(r['EXP_count'])
   assert z['gpu']==int(r['GPU']) and all(z[k+'_B']==int(r[k+'_B']) for k in PIM)
   info=dict(batch=b,baseline=base,grade=GRADE)
   timing.append(dict(**info,TTFT_ms=steps[0]/1e9,TPOT_ms=(total-steps[0])/15e9,E2E_ms=total/1e9,generated_tokens_s=16*B*1e12/total,**{f'decode_{s:02d}_ms':steps[s]/1e9 for s in range(1,16)},GPU_ms=z['gpu']/1e9,ATT_ms=(z['PAGE']+z['ATT'])/1e9,EXP_ms=z['EXP']/1e9,wire_ms=z['wire']/1e9,pei_ms=z['pei']/1e9,alignment_ms=z['alignment']/1e9,ATT_slice_pct=100*att/(96*total),EXP_slice_pct=100*exp/(96*total),peak_ATT=max(z0[k+'_peak'] for z0 in a.values() for k in ['ATT','PAGE']),peak_EXP=max(z0['EXP_peak'] for z0 in a.values()),ECG_reserved_pct=100*exp/(384*total),credit_reserved_pct=100*z['credit_ps']/(192*total),wire_B=z['fragments']*544,issued_queue_ms=0,credit_block_after_issue_ms=0,serial_input_wait_sum_ms=z['ingress_wait_ps']/1e9,GPU_wait_cold_ms=z['EXP_span']/1e9,GPU_wait_PIM_ms=(total-z['gpu'])/1e9))
   for (p,op,st,sli),ss in sorted(sl.items()):sliceout.append(dict(**info,phase=p,op=op,st=st,sl=sli,**ss))
   for p,z in a.items():
    row=dict(**info,phase=p);T=z['total'];E=z['EXP'];A=z['PAGE']+z['ATT'];n=z['EXP_count']
    cp.append(dict(**row,total_ms=T/1e9,**{k+'_ms':z[k]/1e9 for k in cats},combine_blocked_cold_ms=(z['EXP_span']+z['gpu_cast_cold'])/1e9,gpu_wait_cold_ms=z['EXP_span']/1e9,issued_queue_ms=0,pei_credit_rejection_ms=0,exp_share_pct=100*E/T))
    idle.append(dict(**row,ATT_busy_ms=A/1e9,EXP_busy_ms=E/1e9,GPU_busy_ms=z['gpu']/1e9,ATT_idle_ms=(T-A)/1e9,EXP_idle_ms=(T-E)/1e9,GPU_idle_ms=(T-z['gpu'])/1e9,ATT_busy_EXP_idle_ms=A/1e9,EXP_busy_ATT_idle_ms=E/1e9,both_busy_ms=0,credit_hold_sum_ms=z['credit_ps']/1e9,serial_admission_wait_sum_ms=z['ingress_wait_ps']/1e9))
    services.append(dict(**row,rows=n,row_mean_us=z['EXP_work']/n/1e6,service_sum_ms=z['EXP_work']/1e9,critical_ms=E/1e9,paired_rows=z['EXP_paired_tasks'],waves=z['EXP_waves'],overlap_ms=(z['EXP_work']-E)/1e9,refresh_estimate_sum_ms=z['EXP_refresh']/1e9,mac_per_row=4718592,mac_bank_cycles_per_row=294912,supply_stall_bank_cycles_per_row=z['EXP_stall']/n,L32_bank_us_per_row=z['EXP_local']/n/1e6,bytes_per_row=z['EXP_B']//n,row_mac_or_local_floor_us=294912/4/1000,issue_wait_after_grant_ps=0))
    for op in PIM:
     if not z[op]:continue
     counts=[x['rows'] for (phase,o,_,_),x in sl.items() if phase==p and o==op]
     skew.append(dict(**row,device=op,physical_slices=96,used_slices=len(counts),max_rows=max(counts),mean_over_96=sum(counts)/96,cv_96=np.std(counts+[0]*(96-len(counts)))/(sum(counts)/96),peak=z[op+'_peak'],avg_simultaneous_when_active=z[op+'_work']/z[op],paired_fraction=z[op+'_paired_tasks']/z[op+'_count'],critical_ms=z[op]/1e9))
    if base=='B1':
     phaseout.append(dict(**row,B0_core_ms=initial[p]['EXP']/1e9,B1_core_ms=E/1e9,overlap_ms=(z['EXP_work']-E)/1e9,service_phase_delta_ms=(z['EXP_work']-initial[p]['EXP'])/1e9))
   if base=='B1':
    by=defaultdict(Counter);mixed=Counter()
    for x in data(b+'_buffers'):
     k=int(x['step']),int(x['layer']);cnt=list(map(int,x['per_request'].split(',')))
     assert sum(cnt)==int(x['rows']) and len(cnt)==B
     by[k].update(dict(enumerate(cnt)));mixed[k]+=sum(n>0 for n in cnt)>1
    for p in a:
     bound=0;distinct=0;cnt=0;mix=0
     for (s,l),u in ly.items():
      if l not in range(48) or bool(s)!=(p=='Decode'):continue
      att=u['PAGE']+u['ATT'];exp=u['EXP'];g=by[s,l]
      assert bool(sum(g.values()))==bool(exp)
      edges=sum(n>0 for n in g.values())*(B-1)
      lim=min(att,exp) if edges else 0
      bound+=lim;cnt+=bool(edges);distinct+=edges;mix+=mixed[s,l]
      windows.append(dict(batch=b,phase=p,step=s,layer=l,ATT_ps=att,EXP_ps=exp,request_cold_rows=','.join(str(g[i]) for i in range(B)),distinct_ordered_pairs=edges,multi_request_groups=mixed[s,l],same_token_pairs_allowed=0,current_ready_pairs=0,conditional_ceiling_ps=lim))
     bounds.append(dict(batch=b,phase=p,grade='ANALYTICAL_ONLY',candidate_layer_steps=cnt,distinct_request_pairs_summed=distinct,shared_groups=mix,currently_executable_ps=0,conditional_same_layer_core_ceiling_ms=bound/1e9,phase_fraction_pct=100*bound/a[p]['total']))
  print('ledger',b,flush=True)
 for name,seq in [('b0_b1_comparison',timing),('cold_expert_service_breakdown',services),('stage_imbalance_statistics',skew),('resource_idle_interval_analysis',idle),('slice_usage',sliceout),('potential_overlap_upper_bound',bounds),('overlap_windows',windows),('serialization_attribution',phaseout),('layer_comparison',layercheck)]:write(name+'.csv',seq)
 for p in ['Prefill','Decode']:write(p.lower()+'_critical_path.csv',[x for x in cp if x['phase']==p])
 with gzip.GzipFile(str(Q/'layer_timelines.csv.gz'),'wb',mtime=0) as f:
  f.write(b'batch,base,step,layer,op,st,sl,origin,start,end,finish,width,lane\n')
  for r in timeline:f.write((','.join(map(str,r))+'\n').encode())
 save('ledger_check.json',dict(status='PASS',batches=len(refs),steps=96,combines=4608,identical_GPU_calls=True,identical_node_endpoint_multiplicity=True,wire_bytes=sum(x['wire_B'] for x in timing if x['baseline']=='B1'),B1_events=sum(sum(x[k] for k in ['GPU','PAGE','ATT','EXP']) for x in j('full_replays'))))
if __name__=='__main__':process()
