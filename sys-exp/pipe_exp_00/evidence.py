from analysis00 import *
import subprocess
def proof():
 cp=data('cold_expert_service_breakdown');caps=[];examples=[];gpu=[]
 for b in sorted(set(x['batch'] for x in cp)):
  gs={(int(x['step']),int(x['node'])):x for x in data('cold_groups') if x['batch']==b}
  active=[];prev=-1;peaks=Counter()
  for x in data(b+'_buffers'):
   s,l,nd,ex,n,lo,hi,cap,t,u=map(lambda k:int(x[k]),'step layer node expert rows src stop limit admit release'.split())
   assert t>=prev and 0<=lo<hi<=cap and hi-lo==4096*n and t<u;prev=t
   y=gs.pop((s,nd));assert ex==int(y['expert']) and n==int(y['rows']) and int(y['layer'])==l
   active=[a for a in active if a[0]>t]
   assert all(hi<=v or lo>=w for _,v,w in active)
   active.append((u,lo,hi));assert len(active)<=2
   p='Decode' if s else 'Prefill';peaks[p]=max(peaks[p],sum(w-v for _,v,w in active))
  assert not gs
  for p in ['Prefill','Decode']:
   row=next(r for r in cp if r['baseline']=='B1' and r['batch']==b and r['phase']==p)
   n=next(x for x in data('weight_traffic_analysis') if x['batch']==b and x['phase']==p)
   floor=int(n['row_wave_floor']);waves=int(row['waves']);assert waves>=floor
   limit=next(int(x['page_B']) for x in table('runtime_memory_lifetime') if x['case']==b[:2]+'_'+p and x['tensor']=='cold FP16 contiguous')
   caps.append(dict(batch=b,phase=p,peak_cast_B=peaks[p],reserved_B=limit,minimum_row_rounds_by_slice=floor,actual_rounds=waves,excess_rounds_fixed_FIFO_and_capacity=waves-floor))
   steps=[x for x in read(A3/'functional_steps_v3.json') if x['batch']==b and bool(x['step'])==(p=='Decode')]
   unknown=sum((Counter(x['unknown']) for x in steps),Counter())
   params={r['parameter']:r for r in rows(A3/'gpu_missing_shape_parameter_mapping.csv')}
   for op in sorted(set(x['operator'] for x in params.values())):
    keys=[k for k in unknown if params[k]['operator']==op]
    gpu.append(dict(batch=b,phase=p,operator=op,keys=len(keys),calls=sum(unknown[k] for k in keys),unverified_center_ms=sum(round(1000*float(params[k]['u10_b200']))*unknown[k] for k in keys)/1e9,grade=GRADE))
   for x in data('overlap_windows'):
    if x['batch']!=b or x['phase']!=p:continue
    cnt=list(map(int,x['request_cold_rows'].split(',')))
    if not int(x['distinct_ordered_pairs']):continue
    a=next(i for i,n in enumerate(cnt) if n);other=next(i for i in range(len(cnt)) if i!=a)
    examples.append(dict(batch=b,step=x['step'],layer=x['layer'],phase=p,EXP_request=a,EXP_rows=cnt[a],ATT_request=other,dependency='distinct requests; only after EXP request finishes its own attention and route',current_co_ready=False,barriers='whole-batch projections / Hot-before-Cold / Scatter / workspace'))
 assert len(examples)==sum(int(x['candidate_layer_steps']) for x in data('potential_overlap_upper_bound'))
 write('bounded_buffers.csv',caps);write('gpu_gap_impact.csv',gpu);write('distinct_request_witnesses.csv',examples)
 save('dependency_safe_overlap_analysis.json',dict(scope='same layer and generation step; B1 strictly non-pipelined',required=['KV visibility and attention of own request','O, residual, norm, router, top-8, gather','Hot before Cold in B1','all expert returns before scatter and weighted combine','next step consumes sampled token'],forbidden=['same token ATT and dependent EXP','unproduced routing','reuse of live scratch','second active credit or context'],candidate_layer_steps=len(examples),co_ready_pairs=0,actual_overlap_ps=0,conditional='different request IDs only. No timing claim for splitting a mixed group or batch kernel.',upper_bound='sum over candidate layer-steps of min(B1 ATT core union, B1 EXP core union) for fixed durations only. Includes KV stores in Prefill. Ignores microbatch costs and extra conflicts. Excludes cross-layer and cross-step overlap.',witnesses='distinct_request_witnesses.csv'))
 inv=[]
 for x in """ATT/EXP同时执行|BLOCKED|B1 逐阶段互斥，双忙为零|resource_idle_interval_analysis.csv
跨请求数学独立性|CONDITIONAL|至少两请求且有冷行，逐层给出不同请求见证。混合专家组和整批 GPU 算子尚未解耦|distinct_request_witnesses.csv
同请求同 Token|FORBIDDEN|当前层 Attention 必须先产生路由输入，生成步还依赖上次采样|dependency_safe_overlap_analysis.json
整批层间屏障|CONDITIONAL|与其他请求无数值依赖，原图只发布整批结果，未测逐请求就绪时刻。无法分离纯屏障开销|overlap_windows.csv
GPU 等待|OBSERVED|不含热专家和转换，在 PIM 期间 GPU 不执行算子。空闲不代表有已就绪工作|resource_idle_interval_analysis.csv
冷行分布|OBSERVED|每层最多两片。全局平均掩盖层内偏斜|layer_skew.csv
工作区与微批边界|BLOCKED|仅不同请求可作为独立性候选。冷组连续转换必须装入原区，Scatter 与热专家临时量复用，KV 在追加可见、VTB 排空后切换|bounded_buffers.csv
共享端口与信用|OBSERVED|同片单信用，GPU.shared 共用，队列满须重试|bus_fast.csv
同通道异构 PU|BLOCKED|只有混合 DRAM 请求对照，未校准双 PU 竞争|controller_fast.csv""".splitlines():
  inv.append(dict(zip(['topic','status','finding','evidence'],x.split('|'))))
 write('pipeline_opportunity_inventory.csv',inv)
 bus=data('bus_fast')
 assert all(all(int(x['model_'+a])==int(x[a+'_ps']) for a in ['start','finish','queue']) for x in bus)
 assert all(x['status']=='PASS' for x in [j('ledger_check')])
 assert j('extra_validation')['passed'] and j('gates')['restricted_wave_pass']
 assert len(data('native_cycle_decomposition'))==8
 for k in ['before','after']:
  for f in ['files.sha256','head','tracked.diff','status','protected.sha256']:assert sha(Q/k/f)==sha(FZ/f)
 assert subprocess.check_output(['git','status','--porcelain'])==(Q/'after/status').read_bytes()
 changed=0
 for f in ['files.sha256','protected.sha256']:
  for line in (Q/'after'/f).read_text().splitlines():
   h,path=line.split('  ',1)
   if Path(path).stat().st_ctime_ns>=(Q/'after/head').stat().st_mtime_ns:
    assert sha(path)==h;changed+=1
 assert all(sha(Path(p))==v for p,v in read(FZ/'frozen_source_manifest.json')['immutable'].items())
 save('regression_results.json',dict(status='PASS',protected_before_after_equal=True,repo_files=10053,other_files=len((Q/'after/protected.sha256').read_text().splitlines()),rehash=changed,freeze_sha256=sha(FZ/'artifact_checksums.sha256'),run03_sha256=sha(A3/'artifact_checksums.sha256'),run03_rechecks=['99 result digests','ports','capacity','addresses','slot limits','1,165,083 event ledger'],native_detail_fast=142,unmodified_fast_observer=288,controller_replies=747,comm=32,cycle_probe=8,ledger=j('ledger_check'),real_numerical_validation=False,formal=False))
if __name__=='__main__':proof()
