from waves import *
from workload_adapter import Workload
from system_runtime import Runtime
from collections import deque
from itertools import groupby
import gzip,io
from endpoint3 import Endpoint,DESC
w=Workload(FINAL,SRCGPU)
gpu=rows(A3/'gpu_latency_resolution_report.csv')
param={x['parameter']:x for x in rows(A3/'gpu_missing_shape_parameter_mapping.csv')}
ref={x['batch']:x for x in rows(A3/'functional_batches_v3.csv')}
limits=defaultdict(dict)
for x in table('runtime_memory_lifetime'):
 if x['page_B']:limits[x['case']][x['tensor']]=int(x['page_B'])
maps=defaultdict(list)
for r in rows(A2/'normal_tensor_address_bindings.csv'):
 if r['scenario'] in ['reference','all']:maps[r['case'],r['tensor']].append(r)
for case,d in limits.items():
 for name in ['cold FP16 contiguous','GPU credit descriptors','expert_result_FP32_envelope','FP16 KV or QKV packet source','send_staging','receive_staging']:
  off=0
  for r in maps[case,name]:
   assert int(r['tensor_offset'])==off and int(r['stop'])-int(r['start'])==int(r['bytes'])
   off+=int(r['bytes'])
  assert off>=d[name],(case,name,off,d[name])
kv={(x['kv_context_id'],int(x['kv_head']),int(x['block_first'])):(int(x['start']),int(x['stop'])) for x in csvf('kv_cache_mapping')}
ctx={x['kv_context_id']:(int(x['stack_id']),int(x['slice_id'])) for x in csvf('kv_context_mapping')}
def run(b,one):
 path=A3/(b+'_ordered.csv');assert sha(path)==ref[b]['trace_sha256']
 B,L=w.schema['protocol']['cases'][b[:2]]
 rt=Runtime.__new__(Runtime);rt.w=w;rt.batch=b;rt.B=B;rt.L=L
 prefix=b+('_L0' if one else '')
 ft=io.TextIOWrapper(gzip.GzipFile(str(Q/(prefix+'_waves.csv.gz')),mode='wb',compresslevel=1,mtime=0))
 rec=csv.writer(ft);rec.writerow('step layer node op st sl g id ordinal wave lane width origin grant start end release wave_end wire pei align internal_B local_busy_ps command_busy_ps refresh_wait_ps stall_bank_cycles'.split())
 t=0;steps=[];tot=Counter();state=None;peis={};groups=[];bind=[];num=0
 def operator(r):
  nonlocal num
  x=gpu[int(r[4])];assert r[5]==x['operator']
  dur=round(float(x['unit_ns'] or param[x['parameter']]['u10_b200'])*1000)
  origin=m.t;m.issue('GPU','GPU',dur);tot['GPU']+=1;tot['gpu_ps']+=dur;num+=1
  rec.writerow([s,l,r[1],r[5],'GPU','','',r[4],0,num,0,1,origin,origin,origin,m.t,m.t,m.t]+[0]*8)
 def wave(jobs):
  nonlocal num
  assert len(jobs)*64<=lim['GPU credit descriptors'] and min(lim['send_staging'],lim['receive_staging'])>=544
  num+=1;out=m.wave(jobs)
  for i,y in enumerate(out):
   op=y['op'];ep=peis.setdefault(endpoint(y),None)
   if ep is None:ep=peis[endpoint(y)]=Endpoint(kind(y),*endpoint(y))
   tot[op]+=1;tot['grant']+=1
   desc=DESC.pack(tot['grant'],w.batches.index(b),s,l,y['id'],y['st'],y['sl'],y.get('g',0),*y['meta'])
   ep.compact(desc,dict(PAGE=16384,EXP=4096,ATT=10240)[op],y['meta'][4])
   assert ep.state=='FREE' and ep.released==ep.issued
   rec.writerow([s,l,y['node'],op,y['st'],y['sl'],y.get('g',''),y['id'],y['ord'],num,i,len(out),y['origin'],y['grant'],y['start'],y['end'],y['release'],y['wave_end'],y['net'],y['pei_in']+y['pei_out'],y['align'],y['internal_B'],y['local_busy_ps'],y['command_busy_ps'],y['refresh_wait_ps'],y['stall_bank_cycles']])
 def attention(rr):
  queues=defaultdict(deque)
  for r in rr:
   st,sl,u,n=map(int,r[4:8]);cid=r[8];assert n==L+s and cid==w.kv[b[:2],l,u] and ctx[cid]==(st,sl)
   for h in ([3] if s else range(4)):
    for k in ([(n-1)//32] if s else range(n//32)):
     lo,hi=kv[cid,h,k%2];addr=lo+k//2*16384
     assert addr+16384<=hi and addr>>28==st*64+sl
     src=u*10240 if s else u*L*2048+(4*k+h)*16384
     assert src+(10240 if s else 16384)<=lim['FP16 KV or QKV packet source']
     if s:assert (u+1)*16384<=lim['FP32 ATT return']
     meta=[u,n-1,0,src,u*16384,1,0,0] if s else [u,k,0,src,addr&0xffffffff,addr>>32,0,0]
     queues[st,sl].append(dict(op=r[3],st=st,sl=sl,L=n,cid=cid,addr=addr,node=r[1],id=u,ord=u if s else 4*k+h,meta=meta,g=0 if s else h))
  assert len(queues)<=2 and len(rr)==B
  while any(queues.values()):wave([q.popleft() for q in queues.values() if q])
 def cold(rr):
  calls=w.groups(b,s,l);offset=0;spec={}
  for _,_,_,order,e,n,flag in calls.tolist():
   idx=rt.starts[max(0,s-1)*48+l]+order
   assert rt.e[idx]==e and rt.ll[idx]==l and rt.ss[idx]==s and rt.off[idx+1]-rt.off[idx]==n
   if flag:spec[e]=(n,offset,order,int(rt.off[idx]))
   offset+=n
  assert offset==B*(1 if s else L)*8 and offset*8192<=lim['expert_result_FP32_envelope'] and offset*16<=lim['permutation_pair']
  cap=lim['cold FP16 contiguous'];queues=defaultdict(deque)
  for i in range(0,len(rr),3):
   pre,r,post=rr[i:i+3];assert pre[5]=='ColdInputCast' and r[3]=='EXP' and post[5]=='ExpertReturnCast'
   st,sl,g,slot,n,e=map(int,r[4:]);z,base,order,ix=spec.pop(e);assert z==n and n*4096<=cap
   assert all(int(gpu[int(v[4])]['expert_m'])==n for v in [pre,post])
   tag,p=w.loc[l,e];assert tag=='cold' and [int(p[h]) for h in ['stack_id','slice_id','ecg_id','slot']]==[st,sl,g,slot]
   queues[st,sl].append(dict(pre=pre,post=post,st=st,sl=sl,g=g,slot=slot,n=n,id=e,base=base,order=order,ix=ix,i=0,node=r[1]))
  assert not spec and 1<=len(queues)<=2
  # Two fixed FIFO heads. Head zero occupies the low end and head one the high end.
  # A group can only enter once its entire pre-cast fits; no relocation or splitting.
  active={};q=list(queues.values())
  while active or any(q):
   for lane,fifo in enumerate(q):
    if lane in active or not fifo:continue
    a=fifo[0];size=a['n']*4096
    if size+sum(u['n']*4096 for u in active.values())>cap:continue
    a['src']=cap-size if lane else 0;active[lane]=fifo.popleft();operator(a['pre'])
    bind.append(dict(batch=b,step=s,layer=l,expert=a['id'],node=a['node'],rows=a['n'],base=a['base'],src=a['src'],stop=a['src']+size,limit=cap,admit=m.t))
    rids=rt.tok[a['ix']:a['ix']+a['n']]//(1 if s else L)
    bind[-1]['per_request']=','.join(map(str,np.bincount(rids,minlength=B)))
    a['bind']=bind[-1]
   if len(active)==2:assert active[0]['src']+active[0]['n']*4096<=active[1]['src']
   jobs=[]
   for lane,a in sorted(active.items()):
    i=a['i'];dest=(a['base']+i)*8192
    # Positional tags identify the original immutable dispatch row; no new numerical inference.
    ix=a['ix']+i;token=int(rt.tok[ix]);slot=int(rt.slot[ix]);u=token//(1 if s else L)
    assert 0<=u<B and 0<=slot<8
    meta=[u,token,slot,a['src']+4096*i,dest,a['n'],i,a['order']]
    jobs.append(dict(op='EXP',ord=i,meta=meta,**{k:a[k] for k in ('st','sl','g','slot','id','node')}))
   assert jobs;wave(jobs)
   for lane,a in sorted(active.items()):
    a['i']+=1
    if a['i']==a['n']:
     a['bind']['release']=m.t;operator(a['post']);del active[lane]
 with path.open() as f:
  for step,stream in groupby(csv.reader(f),key=lambda r:int(r[0])):
   if one and step>1:break
   s=step
   if s<2:rt.load_phase(s)
   lim=limits[b[:2]+('_Decode' if s else '_Prefill')]
   m=Waves(start=t);m.step=s
   if state is not None:m.states=state
   state=m.states
   for layer,part in groupby(stream,key=lambda r:int(r[2])):
    if one and layer!=0:continue
    l=layer;m.layer=l;lines=list(part)
    if 0<=l<48:
     names=[r[5] if r[3]=='GPU' else r[3] for r in lines]
     assert names.index('O')<names.index('Router')<names.index('Gather')<names.index('Scatter')<names.index('WeightedCombine')
     if 'EXP' in names:assert names.index('Gather')<names.index('ColdInputCast')<names.index('EXP')<names.index('Scatter') and 'HotExpert' not in names[names.index('ColdInputCast'):]
    def typ(r):return 'att' if r[3] in ('ATT','PAGE') else 'cold' if r[3]=='EXP' or r[5] in ['ColdInputCast','ExpertReturnCast'] else 'gpu'
    for ty,pp in groupby(lines,key=typ):
     if ty=='att':attention(list(pp))
     elif ty=='cold':cold(list(pp))
     else:
      for r in pp:operator(r)
   m.check();steps.append(m.t-t);t=m.t
   assert sum(len(z.live) for z in state.values())==B*(1 if one else 48)
   assert all(v==L+s for z in state.values() for v in z.live.values())
   assert all(not z.pending and not z.vtb for z in state.values())
 ft.close();write(prefix+'_buffers.csv',bind)
 for z in state.values():z.live.clear()
 assert all(x.issued==x.released for x in peis.values())
 frags=sum(x.fragments for x in peis.values())
 if not one:
  assert len(steps)==16 and tot['EXP']==int(ref[b]['cold']) and tot['GPU']==int(ref[b]['GPU']) and frags==int(ref[b]['fragments'])
  assert tot['ATT']==720*B and tot['PAGE']==B*48*L//8
  assert tot['gpu_ps']==int(next(x for x in rows(A3/'baseline_resource_statistics_v3.csv') if x['batch']==b)['GPU'])
 print(prefix,t,num,flush=True)
 return dict(batch=b,grade=GRADE,steps_ps=steps,total_ps=t,waves_incl_gpu=num,fragments=frags,**tot)
if __name__=='__main__':
 assert j('gates')['restricted_wave_pass']
 save('layer_first.json',[run(b,True) for b in ref])
 save('full_replays.json',[run(b,False) for b in ref])
