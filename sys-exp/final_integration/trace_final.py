from util_final import *
import trace_reader as tr
import pyarrow as pa
schema=read(D/'workload_schema.json');assert not schema['terminal_probe'] and schema['protocol']['precision']=='BF16'
shutil.copyfile(D/'workload_schema.json',R/'workload_schema.json')
policy={'BF16':.006,'FP32':1e-6}
def check(ids,w,source):
 if w.dtype!=np.float32 or w.shape!=ids.shape or ids.shape[-1]!=8 or ids.min()<0 or ids.max()>=128 or (np.diff(np.sort(ids,axis=-1),axis=-1)==0).any():raise ValueError('identity')
 if not np.isfinite(w).all() or w.min()<0 or (source=='BF16' and np.any(w.view(np.uint32)&65535)):raise ValueError('value')
 err=float(np.abs(w.sum(-1,dtype=np.float64)-1).max())
 if err>policy[source]:raise ValueError('sum')
 return err
def tests():
 ids=np.arange(8);w=np.full(8,.125,np.float32);w[0]+=1/1024;orig=w.copy()
 assert check(ids,w,'BF16')>1e-6 and np.array_equal(w,orig)
 bad=[]
 for name,i,v,src in [('strict',ids,w,'FP32'),('duplicate',ids*0,w,'BF16'),('range',ids+125,w,'BF16'),('sum',ids,w*2,'BF16'),('negative',ids,-w,'BF16'),('finite',ids,w*np.nan,'BF16'),('precision',ids,w+1e-7,'BF16')]:
  try:check(i,v,src)
  except ValueError:bad.append(name)
 assert len(bad)==7 and check(ids,np.full(8,.125,np.float32),'FP32')==0
 save('router_weight_compatibility_tests.json',dict(status='PASS',rejected=bad,unaltered=True))
 save('router_weight_precision_policy.yaml',dict(source='BF16 post FP32 softmax/topk',storage='FP32',renormalize=False,tolerance=policy,dispatch='bitwise exact'))
def table(p):return pa.Table.from_batches(tr.stream(p)).combine_chunks()
def col(t,k):return t[k].chunk(0).to_numpy(zero_copy_only=False)
def flat(t,k):return t[k].chunk(0).values.to_numpy(zero_copy_only=False)
def run():
 tests()
 hot,cold=[{key(x):x for x in rows(R/(a+'_expert_placement.csv'))} for a in ('hot','cold')]
 assert not hot.keys()&cold.keys() and len(cold)==1536 and len(hot)==4608
 mask=np.array([[(l,e) in cold for e in range(128)] for l in range(48)])
 assert all(k in hot or k in cold for k in np.ndindex(48,128))
 requests=defaultdict(list);reqs=[];tokens=[];parts=[];totals=[];tasks=[];counts=[];experts=[];examples={}
 for x in lines(D/'evaluation_manifest.jsonl'):requests[x['batch_id']].append(x)
 assert set(requests)=={f'{c}-{i:02}' for c in schema['protocol']['cases'] for i in range(10)}
 for batch,pp in sorted(requests.items()):
  path=D/'results/evaluation/batches'/batch;log=read(path/'done.json');case=batch[:2];B,L=schema['protocol']['cases'][case]
  req=[r['request_id'] for r in pp];gen=np.array(log['generated']);inp=np.array([r['input_ids'] for r in pp])
  assert log['request_ids']==req and gen.shape==(B,16) and inp.shape==(B,L) and log['finite'] and log['gen']==16
  for u,r in enumerate(pp):
   assert hashlib.sha256(inp[u].astype('<i4').tobytes()).hexdigest()==r['prompt_hash']
   reqs.append(dict(case=case,batch_id=batch,request_index=u,request_id=req[u],task_type=r['task_type'],prompt_sha256=r['prompt_hash'],length=L,generated=gen[u].tolist(),eos_batch=log['eos_positions']))
   for s in range(16):
    tokens.append(dict(batch_id=batch,request_id=req[u],phase='DECODE' if s else 'PREFILL',step=s,input_start=L+s-1 if s else 0,input_count=1 if s else L,context=L+s,consumed=int(gen[u,s-1]) if s else 'evaluation_manifest.jsonl#'+req[u],generated=int(gen[u,s])))
  for phase in schema['phases']:
   pre=phase=='PREFILL';T=1 if pre else 15;N=B*L if pre else B;M=T*48;step=int(not pre);name=batch+'_'+phase+'.parquet'
   paths=[D/('evaluation_'+k+'_trace.parquet')/name for k in [phase.lower(),'dispatch']]
   for p,k in zip(paths,['router','dispatch']):
    file=phase+'_'+k+'.parquet';assert sha(p)==log['files'][file]
    parts.append(dict(batch=batch,phase=phase,kind=k,path=str(p.relative_to(D)),sha256=log['files'][file],bytes=p.stat().st_size))
   a,d=map(table,paths)
   for tab in (a,d):
    for k,v in dict(run_id=schema['run_id'],batch_id=batch,phase=phase,dataset_split='EVALUATION',workload_id=case).items():assert tab[k].unique().to_pylist()==[v]
   assert a.num_rows==N*M and col(a,'valid_token').all()
   ar=a['request_id'].chunk(0).dictionary_encode()
   assert ar.dictionary.to_pylist()==req and (ar.indices.to_numpy().reshape(M,N)==np.arange(N)//(N//B)).all()
   rid=d['request_id'].chunk(0);u=rid.values.dictionary_encode()
   assert (np.diff(rid.offsets.to_numpy())==B).all() and u.dictionary.to_pylist()==req and (u.indices.to_numpy().reshape(-1,B)==np.arange(B)).all()
   pos=np.arange(N)[None,:]%L if pre else L+np.arange(15)[:,None]
   for k,val in [('token_id',inp.reshape(1,N) if pre else gen[:,:15].T),('token_position',pos),('context_length',pos+1)]:
    assert (col(a,k).reshape(T,48,N)==val[:,None,:]).all()
   for k,val in [('layer_id',np.arange(M)%48),('decode_step',np.arange(M)//48+step)]:assert (col(a,k).reshape(M,N)==val[:,None]).all()
   ids=flat(a,'selected_expert_ids').reshape(M,N,8);w=flat(a,'router_weights').reshape(ids.shape)
   err=check(ids,w,'BF16');cm=mask[np.arange(M)[:,None,None]%48,ids];assert np.array_equal(cm.ravel(),flat(a,'cold_hits'))
   layer=col(d,'layer_id');steps=col(d,'decode_step');j=(steps.astype(int)-step)*48+layer;e=col(d,'expert_id');n=col(d,'expert_token_count')
   assert layer.min()>=0 and layer.max()<48 and e.max()<128 and j.min()==0 and j.max()==M-1 and np.all(np.diff(j)>=0) and n.min()>0
   assert len(np.unique(j*128+e))==len(j) and (np.bincount(j,weights=n)==N*8).all()
   order=np.arange(len(j))-np.maximum.accumulate(np.where(np.r_[True,np.diff(j)>0],np.arange(len(j)),0))
   assert np.array_equal(order,col(d,'dispatch_order')) and np.array_equal(mask[layer,e],col(d,'cold'))
   for k in ['expert_input_shape','expert_output_shape']:assert np.array_equal(flat(d,k).reshape(-1,2),np.column_stack([n,n*0+2048]))
   for k in ['original_token_indices','scatter_indices','topk_slot','router_weights','request_index']:assert np.array_equal(np.diff(d[k].chunk(0).offsets.to_numpy()),n)
   top=flat(d,'original_token_indices');slot=flat(d,'topk_slot')
   assert np.array_equal(top,flat(d,'scatter_indices')) and np.array_equal(flat(d,'request_index'),top//(N//B)) and slot.max()<8
   idx=(top*8+slot).reshape(M,N*8)
   assert (np.sort(idx,axis=1)==np.arange(N*8)).all()
   for arr,target in [(ids,np.repeat(e,n)),(w.view(np.uint32),flat(d,'router_weights').view(np.uint32))]:
    assert np.array_equal(np.take_along_axis(arr.reshape(M,-1),idx,axis=1).ravel(),target)
   z=np.zeros((M,128),np.int32);z[j,e]=n;counts.append(z.reshape(T,48,128))
   experts.append(np.column_stack([np.full(len(e),len(counts)-1),steps,layer,order,e,n,mask[layer,e]]).astype(np.int32))
   cr=mask[layer,e];assert cr.sum()>0
   for want in ([2,3] if pre else [1,2,3]):
    q=np.flatnonzero(cr&(n==want)&(layer==0)&np.isin(e,[v for l,v in cold if l==0 and cold[l,v]['slice_id']=='3']))
    if len(q) and (phase,want) not in examples:examples[phase,want]=d.slice(int(q[0]),1).to_pylist()[0]
   ref=np.load(path/(phase+'_counts.npy'))
   assert np.array_equal(z.reshape(T,48,128).sum(0),ref.sum(0))
   for b in range(B):
    sub=ids.reshape(T,48,B,-1,8)[:,:,b]
    derived=np.bincount((np.arange(48)[None,:,None,None]*128+sub).ravel(),minlength=6144).reshape(48,128)
    assert np.array_equal(ref[b],derived)
    tasks.append(dict(case=case,batch=batch,phase=phase,request=req[b],task_type=pp[b]['task_type'],cold=int(derived[mask].sum()),total=int(derived.sum())))
   totals.append(dict(case=case,batch_id=batch,phase=phase,router_rows=M*N,selections=M*N*8,cold=int(cm.sum()),calls=len(e),cold_calls=int(cr.sum()),max_error=err))
   del a,d,ids,w,cm,idx,top,slot,arr,target,tab
  print(batch,flush=True)
 np.save(R/'counts.npy',np.concatenate(counts));np.save(R/'calls.npy',np.concatenate(experts))
 save('local_examples.json',list(examples.values()))
 for k,v in [('workload_request_inventory',reqs),('workload_token_inventory',tokens),('evaluation_partitions',parts),('batch_statistics',totals),('task_type_requests',tasks)]:write(k+'.csv',v)
 phases={}
 for phase,expected in zip(schema['phases'],[15974400,187200]):
  sub=[r for r in totals if r['phase']==phase];agg={k:sum(x[k] for x in sub) for k in ['router_rows','selections','cold','calls','cold_calls']}
  assert agg['router_rows']==expected and agg['selections']==expected*8
  phases[phase]=dict(status='PASS',**agg,max_error=max(r['max_error'] for r in sub),batches=len(sub),requests=len(reqs),terminal_probe=False)
  save(phase.lower()+'_trace_validation.json',phases[phase])
 save('router_trace_import_manifest.json',dict(source='SYS-EXP-GPU-A100',run=schema['run_id'],schema=sha(D/'workload_schema.json'),reader=sha(D/'trace_reader.py'),partition_index=sha(R/'evaluation_partitions.csv'),batch_rows=8192,max_materialized='one phase of one batch',phases=phases))
 save('router_weight_conservation_report.json',dict(phases=phases,bitwise_dispatch=True,renormalized=False))
 save('dispatch_conservation_validation.json',dict(status='PASS',phases=phases,checks=['bijection by (token,slot)','scatter=token','expert and weight exact','request order and per-request counts','nonempty shape and dispatch order','all 6144 targets'],missing=0,duplicates=0,scope='logical only'))
 save('physical_expert_dispatch_manifest.json',dict(call_index='calls.npy',columns='partition step layer order expert count cold'.split(),partition='2*sorted_batch_index + (phase==DECODE)',counts_axes='[batch*16+step,layer,expert]',expanded='trace_reader.expand on evaluation_partitions.csv, join by (layer_id,expert_id) to hot_expert_placement or cold_expert_placement',destinations=['GPU local Normal weights per recorded stack','EXP local ECG banks only'],no_remote_weight_reads=True,sha=sha(R/'calls.npy')))
if __name__=='__main__':run()
