from cutil import *
import gpu_adapter as ga
def key(x):return (x['phase'],x['operator'],int(x['B']),int(x['L']),int(x['expert_m']))
def run():
 data=rows(SRCGPU/'gpu_operator_measurements.csv')
 train=ga.GPUModel(data,reviewed=True)
 assert train.train==csvf('gpu_latency_lookup_table_imported')
 reviewed=[r for r in data if r['measurement_status']=='MEASURED' and r['dtype']=='BF16' and r['cache']=='steady']
 assert 'x.to(dt)' in (SRCGPU/'scripts/bench.py').read_text()
 ext=[r for r in reviewed if r['split']=='holdout' and r['operator_name'] in ('HotExpert','ExpertReturnCast')]
 # Keep Model B's original independent series intact. Exact overrides are separately versioned.
 exact={(r['phase'],r['operator_name'],int(r['batch_size']),int(r['sequence_length']),int(r['expert_token_count'])):r for r in reviewed if r['group'] not in ('local','grouped') and r['operator_name']!='UnevenExperts'}
 cross=defaultdict(list)
 for r in reviewed:
  if r['operator_name']=='CrossHalfCast':
   shape=json.loads(r['tensor_shapes']);m=shape['inputs'][0][0]
   assert r['kernel_implementation']=='cross' and shape==dict(inputs=[[m,2048]],outputs=[[m,2048]])
   cross[r['phase'],m].append(r)
 deps=dict(PositionEmbedding='Embedding->RoPE',RouterWeightCast='TopK->DispatchIndices',RouterWeightWiden='expert joins->Scatter',DispatchIndices='RouterWeightCast->Gather',ColdInputCast='Gather or previous expert->D',KVToATT='KVExport->B',QKVToATT='RoPE->B')
 reasons=dict(PositionEmbedding='cos/sin generation outside measured rotation',RouterWeightCast='8 columns and FP32 input; TopK returns FP32',RouterWeightWiden='8 columns, not 2048',DispatchIndices='permutation not index_select or index_copy',ColdInputCast='no identical contiguous CrossHalfCast m and phase; no basic-op interpolation',KVToATT='KVExport copies BF16 only',QKVToATT='no measured QKV pack and cast')
 counts=Counter();moved=Counter();gaps=[];result=[];used=set()
 for r in csvf('gpu_workload_shape_inventory'):
  p,op,b,l,m=key(r);n=m or b*l;c=int(r['calls']);old=r['status'];r['prior']=old
  if old in ['EXACT_LOOKUP','INTERPOLATED']:
   if key(r) in exact:
    x=exact[key(r)]
    assert x['tensor_shapes']==r['shape'] and x['kernel_implementation']==r['implementation'] and x['mode']==r['mode']
    if x in ext:
     r.update(status='EXACT_LOOKUP',source_points=x['point'],unit_ns=x['median_latency_ns'],qualification='v2 exact only, former holdout')
    else:assert float(r['unit_ns'])==train.predict(x)[0]
   else:
    x=dict(exact[p,op,0,0,1],expert_token_count=str(m),tensor_shapes=r['shape'])
    assert train.predict(x)==(float(r['unit_ns']),'B')
  elif op=='ColdInputCast' and cross[p,m]:
   t=cross[p,m];assert len(t)==1
   x=t[0];r.update(status='EXACT_LOOKUP',shape=x['tensor_shapes'],implementation='cross',mode='diagnostic',source_points=x['point'],unit_ns=x['median_latency_ns'],qualification='v2 exact contiguous BF16 to FP16 only, no packing')
  else:
   size=dict(PositionEmbedding=512*l,RouterWeightCast=48*n,RouterWeightWiden=48*n,DispatchIndices=8*n*8*2,ColdInputCast=8192*n,KVToATT=4096*n,QKVToATT=20480*n)[op]
   r.update(parameter=f't_{p}_{op}_{b}_{l}_{m}',dependency=deps[op],bytes_per_call=size,bytes_scope='output sin+cos only' if op=='PositionEmbedding' else 'index permutation pair only, excludes one-hot workspace' if op=='DispatchIndices' else 'read + write',qualification=reasons[op],evidence='MISSING')
   gaps.append(r)
  if r['unit_ns']:
   used.update(r['source_points'].split('|'));r.update(known_ns=float(r['unit_ns'])*c,evidence='MEASURED' if r['status']=='EXACT_LOOKUP' else 'CALIBRATED')
  if old!=r['status']:moved[op]+=c
  counts[r['status']]+=c;result.append(r)
 assert sum(counts.values())==2377565 and len({key(x) for x in result})==len(result)
 lookup=[dict(x,role='v2_exact_only' if x in ext else 'v1_source',version='00C-v2') for x in reviewed if x['point'] in used]
 assert len(lookup)==len(used)
 write('gpu_latency_lookup_table_final.csv',lookup);write('gpu_latency_resolution_report.csv',result)
 write('remaining_gpu_timing_gaps.csv',gaps)
 write('gpu_latency_parameter_register.csv',[dict(parameter=x['parameter'],phase=x['phase'],shape=x['shape'],calls=x['calls'],bytes=x['bytes_per_call'],scope=x['bytes_scope'],dependency=x['dependency'],grade='MISSING',reason=x['qualification']) for x in gaps])
 v=jf('gpu_latency_readiness')
 save('gpu_operator_equivalence_validation.json',dict(status='PASS',review='A100 steady BF16, original benchmarks, never substitute full HF inference',equivalence=v['implementation_limits'],inclusive=['HotExpert swiglu','causal SDPA','RoPE rotation','weighted_sum_fp32'],excluded=reasons,extended='same-shape contiguous x.to(float16) only, source scripts/bench.py',sources={x:sha(SRCGPU/x) for x in ['original/benchmark.py','scripts/bench.py','gpu_operator_measurements.csv']}))
 save('gpu_latency_coverage_final.json',dict(version='00C-v2',counts=counts,moved_to_exact=moved,former_holdout_exact=[x['point'] for x in lookup if x['role']=='v2_exact_only'],old_independent_only=jf('gpu_model_error_limits'),new_independent='NOT_VALIDATED',model_B='original train only, no extrapolation',missing_shapes=len(gaps),missing_calls=sum(int(r['calls']) for r in gaps),known_ns=sum(float(r['known_ns']) for r in result if r['unit_ns']),complete='BLOCKED'))
if __name__=='__main__':run()
