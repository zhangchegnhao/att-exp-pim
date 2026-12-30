from contract import *
from itertools import product
def params(op,B,L,m):
 n=B*L
 # Logical operand bytes at operation boundary. Intermediates explicitly separate.
 if op=='PositionEmbedding':return 4*(L+64),512*L,8,5000+64*L,'FP32 pos x inv, concat, cos/sin BF16, contiguous broadcast. trig premium 5000 ns + 1 ns/frequency pair'
 if op=='DispatchIndices':return n*64,n*128,9,8000+8*n,'int64 IDs, one_hot then expert/slot/token nonzero, packed forward and inverse. compaction premium 8000 ns + 1 ns/slot'
 if op.startswith('RouterWeight'):return (32*n,16*n,1,0,'normalized FP32 to contiguous BF16') if op.endswith('Cast') else (16*n,32*n,1,0,'contiguous BF16 to FP32')
 if op=='ColdInputCast':return 4096*m,4096*m,1,0,'gathered contiguous BF16 group to FP16'
 if op=='KVToATT':return n*2048,n*2048,2,0,'two cast copies into block/head/K or V/16-token tile, V transposed'
 if op=='QKVToATT':return B*10240,B*10240,3,0,'three strided BF16 to FP16 copies in Q,K,V order per context'
 raise ValueError(op)
def main():
 assert sha(Q/'gpu_latency_resolution_report.csv')==sha(A2/'gpu_latency_resolution_report.csv')
 grid={f'u{u}_b{b}':dict(setup_us=u,GBs=b) for u,b in product([2,10,50],[50,200,800])}
 save('gpu_exploratory_timing_scenarios.yaml',dict(grade='UNCALIBRATED_SCAN_ONLY',formula_ns='assumed launches * setup_us * 1000 + (logical input + output bytes) / GBs + premium_ns',grid=grid,bounds=None,launch_counts='candidate logical stages, not observed kernels',scratch='intermediate tensor traffic excluded from interface bytes. Dispatch int64 dense mask separately budgeted, index temporaries before Gather can use expert_dispatch_top8. Position scratch and outputs checked separately.',full_cases='u10_b200 and B3 reference, arithmetic middle only. K1 grid and link sweep separately.'))
 targets=rows(A2/'future_targeted_gpu_measurements.csv');g=data('gpu_latency_resolution_report')
 miss={x['parameter']:x for x in g if not x['unit_ns']}
 assert len(miss)==len(targets)==1304 and set(miss)=={x['parameter'] for x in targets}
 out=[];sums=Counter();counts=Counter()
 for x in targets:
  op=x['operator'];k=x['parameter'];calls=int(x['calls']);counts[op]+=calls
  assert all(x[z]==miss[k][z] for z in ['phase','B','L','expert_m','operator','calls'])
  B,L,m=[int(x[z]) for z in ('B','L','expert_m')]
  r,w,p,extra,rule=params(op,B,L,m)
  vals={key:p*v['setup_us']*1000+(r+w)/v['GBs']+extra for key,v in grid.items()}
  for key,v in vals.items():assert math.isfinite(v) and v>0;sums[key]+=v*calls
  out.append(dict(parameter=k,operator=op,calls=calls,read_B=r,write_B=w,assumed_launches=p,premium_ns=extra,operation=rule,unit='ns',source='run03 uncalibrated grid',**vals))
  x.update(implementation=rule,logical_read_B=r,logical_write_B=w,split='target',shape=x['shape'].split(', interface')[0])
 assert sum(counts.values())==253016 and len(counts)==7
 assert all(float(x['unit_ns'])>0 and math.isfinite(float(x['unit_ns'])) for x in g if x['unit_ns'])
 write('targeted_gpu_calibration_manifest.csv',targets);write('gpu_missing_shape_parameter_mapping.csv',out)
 save('gpu_sensitivity_validation.json',dict(status='PASS',known_calls=sum(int(x['calls']) for x in g if x['unit_ns']),unknown_counts=counts,keys=len(out),grid_values=9*len(out),missing_component_ns_60_batches=sums,grade='input scan only, no measured range, no system timings here'))
 pack=Q/'targeted_gpu_calibration_scripts';pack.mkdir(exist_ok=True)
 shutil.copyfile(Q/'targeted_gpu_calibration_manifest.csv',pack/'targets.csv')
 held=[]
 for op in counts:
  B,L,m={'ColdInputCast':(0,0,2931),'QKVToATT':(2,1,0)}.get(op,(2,1024,0))
  assert not any(x['operator']==op and (B,L,m)==tuple(int(x[z]) for z in ('B','L','expert_m')) for x in targets)
  held.append(dict(parameter='holdout_'+op,operator=op,B=B,L=L,expert_m=m,phase='Decode' if L==1 else 'Prefill',split='new_holdout'))
 write('targeted_gpu_calibration_scripts/holdout.csv',held)
if __name__=='__main__':main()
