from util_final import *
import gpu_adapter as ga
from functools import lru_cache
lut=rows(R/'gpu_latency_lookup_table_imported.csv');model=ga.GPUModel(lut,reviewed=True)
index={(r['phase'],r['operator_name'],int(r['batch_size']),int(r['sequence_length']),r['expert_token_count']):r for r in lut if r['dtype']=='BF16' and r['cache']=='steady'}
notes={'RMSNorm':'benchmark F.rms_norm vs model explicit variance','FinalNorm':'last row only vs full hidden norm','QNorm':'native vs explicit variance/layout','KNorm':'native vs explicit variance/layout','SDPA':'GQA flash causal proxy, model backend equivalence unverified','Gather':'packed index_select vs per expert indexing','Scatter':'packed index_copy vs incremental index_add','WeightedCombine':'FP32 sum, not actual BF16 per-expert index_add','AttentionOutput':'diagnostic repack only','KVExport':'contiguous local copy only','HotExpert':'single serial dense SwiGLU, no grouped substitution','RoPE':'rotation only, position source separate','TopK':'FP32 renorm before BF16 cast'}
miss={'PositionEmbedding':('UNSUPPORTED','FP32 frequencies cos sin -> BF16 [1,L,128]'),'RouterWeightWiden':('UNSUPPORTED','BF16 -> FP32 [m,8] for packed combine'),'RouterWeightCast':('UNSUPPORTED','FP32 -> BF16 [m,8]'),'DispatchIndices':('UNSUPPORTED','one_hot/where and permutation [m,8,128]'),'ColdInputCast':('BLOCKED','BF16 -> FP16 [cold m,2048], interface not approved'),'KVToATT':('BLOCKED','BF16 -> FP16 K,V [b,4,L,128]'),'QKVToATT':('BLOCKED','BF16 -> FP16 Q,K,V [b,32+4+4,1,128]')}
@lru_cache(None)
def resolve(p,op,b,l,m):
 n=m or b*l;tokens=b if op in ['LMHead','Sampling','FinalNorm'] else n*8 if op in ('Gather','Scatter') else n
 val=None;points='';shapes='';flops=0;impl='';mode='';grade=notes.get(op,'matrix implementation')
 if op in miss:
  status,grade=miss[op];shapes=grade;impl='unresolved'
 else:
  r=index[p,op,b,l,'1' if m else '0'].copy()
  impl=r['kernel_implementation'];mode=r['mode']
  if m:
   a=json.loads(r['tensor_shapes']);a['inputs'][0][0]=a['outputs'][0][0]=m
   r.update(tensor_shapes=json.dumps(a,separators=(',',':')),expert_token_count=str(m))
  shapes=r['tensor_shapes']
  try:
   val,k=model.predict(r);status='EXACT_LOOKUP' if k=='A' else 'INTERPOLATED'
   if k=='A':points=index[p,op,b,l,str(m)]['point']
   else:
    dom=model.series[ga.signature(r)];lo=max(x for x in dom if x<m);hi=min(x for x in dom if x>m)
    points='|'.join(index[p,op,b,l,str(x)]['point'] for x in (lo,hi))
    assert lo<m<hi and math.isclose(val,ga.interpolate(dom,m))
  except ValueError:status='UNSUPPORTED';grade='outside measured series'
  if impl=='linear':flops=ga.features(r)[0]
  if op=='HotExpert':flops=6*m*2048*768
  if op=='SDPA':flops=4*b*32*l*l*128
 return dict(phase=p,operator=op,B=b,L=l,expert_m=m,precision='BF16',cache='steady',implementation=impl,mode=mode,shape=shapes,status=status,source_points=points,unit_ns=val,tokens=tokens,matmul_FLOPs=flops,qualification=grade)
hist=Counter();cases=defaultdict(Counter)
for x in rows(R/'graph_shape_counts.csv'):
 k=(x['phase'],x['op'],int(x['b']),int(x['length']),int(x['m']))
 hist[k]+=int(x['calls']);cases[x['case']][k]+=int(x['calls'])
def detail(h):
 for k,c in h.most_common():
  r=resolve(*k);v=r['unit_ns']
  yield dict(**r,calls=c,token_visits=r['tokens']*c,FLOPs=r['matmul_FLOPs']*c,known_ns=None if v is None else c*v)
allrows=list(detail(hist))
write('gpu_workload_shape_inventory.csv',allrows)
write('gpu_unsupported_shapes.csv',[x for x in allrows if x['unit_ns'] is None])
summary=[]
for name,h in [('ALL',hist),*sorted(cases.items())]:
 for phase in ['ALL','Prefill','Decode']:
  a=[x for x in detail(h) if phase in ('ALL',x['phase'])]
  for status in ['EXACT_LOOKUP','INTERPOLATED','UNSUPPORTED','BLOCKED']:
   sub=[x for x in a if x['status']==status]
   entry=dict(case=name,phase=phase,status=status,shapes=len(sub),shape_share=len(sub)/len(a))
   for field in ['calls','token_visits','FLOPs','known_ns']:
    v=sum(x[field] or 0 for x in sub);den=sum(x[field] or 0 for x in a)
    blank=field=='known_ns' and status in ('UNSUPPORTED','BLOCKED')
    entry[field]=None if blank else v;entry[field+'_share']=None if blank else v/den
   summary.append(entry)
write('gpu_latency_coverage_by_workload.csv',summary)
write('gpu_latency_coverage_by_shape.csv',[x for x in summary if x['case']=='ALL'])
write('gpu_latency_coverage_by_call.csv',[dict(operator=op,phase=p,status=t,calls=sum(x['calls'] for x in allrows if (x['operator'],x['phase'],x['status'])==(op,p,t))) for op,p,t in sorted({(x['operator'],x['phase'],x['status']) for x in allrows})])
calls=np.load(R/'calls.npy',mmap_mode='r')
for op,cold in [('HotExpert',0),('ExpertReturnCast',1)]:
 for p,par in [('Prefill',0),('Decode',1)]:
  x=calls[(calls[:,0]%2==par)&(calls[:,6]==cold),5]
  assert Counter(x)=={r['expert_m']:r['calls'] for r in allrows if r['operator']==op and r['phase']==p}
try:ga.interpolate({1:1,2:2},3);raise AssertionError
except ValueError:pass
save('gpu_latency_readiness.json',dict(status='CONDITIONAL_GO',complete_timing='NO_GO',scope='steady BF16 kernel shapes of proposed strict blocking path. Diagnostic repack counted as a shape only. No claim of full HF implementation match.',missing=miss,implementation_limits=notes,unique_key='phase,op,B,L,m; scalar experts independent of batch',flops='linear + 3 expert matrices + dense QK/PV, 2 FLOP/MAC; excludes scalar, indexing and elementwise work',token_visits='operator input rows, packed gather/scatter use 8m, last heads B; not unique tokens',latency_share='known subset only, no duration for uncovered work',excluded=['GroupedGate','UnevenExperts','ActualCombine','FullLogits','host-only sync','Model C','A800'],summary=summary[:4]))
