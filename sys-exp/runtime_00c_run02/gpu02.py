from common02 import *
import gpu
spec={
 'PositionEmbedding':('t_position','position IDs + FP32 inv_freq → FP32 angle cos/sin → BF16 cos/sin','contiguous [1,L,128] x 2, broadcast B. Decode requires actual position, shared table policy unresolved','RoPE consumes precomputed cos/sin','original/benchmark.py:60,113-118'),
 'DispatchIndices':('t_dispatch','int64 Top8 IDs → one_hot/where, expert order, forward and inverse int64 permutation','[B*L,8,128] workspace stress bound only. Measure trace-dependent indices, allocation, compaction and synchronization','Gather/Scatter consume indices. Neither builds them','original/benchmark.py:99-105,119-124'),
 'RouterWeightCast':('t_cast','FP32 normalized Top8 → BF16','contiguous [B*L,8], preserve slot order','TopK ends in FP32; FromFP32 width differs','original/benchmark.py:100-103,119-125'),
 'RouterWeightWiden':('t_cast','BF16 selected weights → FP32','contiguous [B*L,8], packed order before combine','WeightedCombine receives FP32 weights, casts other operand only','original/benchmark.py:100,123'),
 'ColdInputCast':('t_cast','BF16 cold activation → FP16','contiguous [expert_m,2048], gathered group view. Excludes indexing and wire','CrossHalfCast requires identical M, phase and direction. No extrapolation','scripts/bench.py:51-53'),
 'KVToATT':('t_pack_kv','BF16 K,V → FP16 Layout D','[B,4,L,128] x2, KVExport already pays BF16 copy. Charge conversion and page order only. Verify strides and tail masks','contiguous_copy has no cast or Layout D pack','original/benchmark.py:70,130'),
 'QKVToATT':('t_pack_qkv','BF16 rotated Q,K and V → FP16 packets','[B,32/4/4,1,128] distinct sources, Q groups, K lines and V append. Include stride conversion and copy once','no composite QKV routing benchmark','original/benchmark.py:60,116 and scripts/bench.py:49-53')}
def check(values,keys):
 require(isinstance(values,dict) and set(values)==set(keys),'missing or unknown key')
 for x in values.values():require(type(x) in (float,int) and x>0 and math.isfinite(x),'invalid ns')
 return True
def audit():
 gpu.run();g=data('remaining_gpu_timing_gaps')
 assert sha(Q/'gpu_latency_resolution_report.csv')==sha(A1/'gpu_latency_resolution_report.csv')
 assert len(g)==1304 and all(not x['unit_ns'] and not x['known_ns'] for x in g)
 counts=j('gpu_latency_coverage_final')['counts']
 assert counts['BLOCKED']==113816 and counts['UNSUPPORTED']==139200
 reviewed=[r for r in rows(SRCGPU/'gpu_operator_measurements.csv') if r['measurement_status']=='MEASURED' and r['dtype']=='BF16' and r['cache']=='steady']
 assert not set(spec).intersection(r['operator_name'] for r in reviewed)
 matches={(x['phase'],json.loads(x['tensor_shapes'])['inputs'][0][0]) for x in reviewed if x['operator_name']=='CrossHalfCast'}
 targets=[];audit=[];parameters={}
 for k,(f,op,layout,reject_reason,source) in spec.items():
  a=[r for r in g if r['operator']==k]
  if k=='ColdInputCast':assert all((x['phase'],int(x['expert_m'])) not in matches for x in a)
  audit.append(dict(operator=k,keys=len(a),calls=sum(int(r['calls']) for r in a),function=f,operation=op,proposed_layout=layout,dependency=a[0]['dependency'],no_equivalent=reject_reason,evidence=source,status=a[0]['status']))
  for x in a:
   item={u:x[u] for u in ['parameter','phase','operator','B','L','expert_m','shape','calls','dependency','bytes_per_call','bytes_scope']}
   item.update(function=f,layout=layout,method='A100-SXM4-80GB, steady BF16, isolated CUDA events + synchronized wall, warmup 20, 100 repeats, p50/p95, peak B, checksum, capture actual strides and allocator, new holdout split before fitting',grade='UNMEASURED')
   targets.append(item);parameters[x['parameter']]=None
 assert len(parameters)==1304
 assert reject(check,{},parameters) and reject(check,dict.fromkeys(parameters,0),parameters) and reject(check,dict.fromkeys(parameters,float('nan')),parameters)
 write('gpu_missing_operator_audit.csv',audit);write('future_targeted_gpu_measurements.csv',targets)
 save('gpu_timing_parameter_spec.yaml',dict(unit='ns per launch including measured operation, never double charge memory',source='future_targeted_gpu_measurements.csv',validation='one finite positive value per key per scenario; null blocks execution',grade='SYMBOLIC_TIMING',credible_range=None,scan_points=[],parameters=parameters))
 save('gpu_operator_equivalence_v2.json',dict(v2=j('gpu_operator_equivalence_validation'),reviewed_rows=len(reviewed),exact_new=0,additional_audit=audit,independent_holdout='NOT_VALIDATED'))
 save('gpu_timing_closure_readiness.json',dict(decision='NO_GO',counts=counts,known_calls=sum(counts.values())-253016,known_share=(sum(counts.values())-253016)/sum(counts.values()),missing=253016,keys=1304,negative_tests=['missing','zero','nan'],source='00C-v2 unchanged, no new GPU collection',scan='positive values supplied externally only, no reference',independent_error='MISSING'))
def scan(file):
 cfg=conf('gpu_timing_parameter_spec.yaml');values=read(file);check(values,cfg['parameters'])
 return dict(grade='UNCALIBRATED_SCAN_ONLY',missing_component_ns=sum(values[r['parameter']]*int(r['calls']) for r in data('remaining_gpu_timing_gaps')))
if __name__=='__main__':
 if len(sys.argv)==1:audit()
 else:print(json.dumps(scan(sys.argv[1])))
