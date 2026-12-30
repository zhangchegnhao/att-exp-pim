"""Offline graph builder. No clock, scheduler or implicit latency. Use the SYS-EXP environment."""
import os,sys,json,csv
from pathlib import Path
from collections import Counter
import numpy as np
if os.getenv('ARROW_SITE'):sys.path.append(os.environ['ARROW_SITE'])
import pyarrow as pa
import pyarrow.compute as pc
from functools import lru_cache
class Workload:
 def __init__(self,root=None,source=None):
  self.root=Path(root or os.getenv('R',Path(__file__).parent))
  self.source=Path(source or os.getenv('D',self.root.parent/'work/SYS-EXP-GPU-A100'))
  sys.path.append(str(self.source))
  import trace_reader
  self.reader=trace_reader
  def read(file):
   with open(self.root/file) as f:return list(csv.DictReader(f))
  self.schema=json.loads((self.root/'workload_schema.json').read_text())
  self.requests=read('workload_request_inventory.csv');self.tokens=read('workload_token_inventory.csv')
  self.batches=sorted({r['batch_id'] for r in self.requests})
  self.loc={(int(x['layer_id']),int(x['expert_id'])):(tag,x) for tag in ['hot','cold'] for x in read(tag+'_expert_placement.csv')}
  self.calls=np.load(self.root/'calls.npy',mmap_mode='r')
  self.offset=np.r_[0,np.cumsum(np.bincount((self.calls[:,0]//2*16+self.calls[:,1])*48+self.calls[:,2],minlength=46080))]
  self.kv={(x['case'],int(x['layer_id']),int(x['request_id'])):x['kv_context_id'] for x in read('kv_context_mapping.csv')}
 def load_workload_manifest(self):return self.schema
 def iter_prefill_requests(self,batch=None):return (x for x in self.requests if batch is None or x['batch_id']==batch)
 def iter_decode_steps(self,batch=None):return (x for x in self.tokens if int(x['step']) and (batch is None or x['batch_id']==batch))
 def resolve_expert_location(self,layer,expert):return self.loc[layer,expert]
 def stream(self,batch,step,layer,dispatch=False):
  if batch not in self.batches or not 0<=step<16 or not 0<=layer<48:raise ValueError('bad partition')
  ph='DECODE' if step else 'PREFILL';name='dispatch' if dispatch else ph.lower()
  for a in self.reader.stream(self.source/f'evaluation_{name}_trace.parquet'/f'{batch}_{ph}.parquet'):
   t=a.filter(pc.and_(pc.equal(a['layer_id'],layer),pc.equal(a['decode_step'],step)))
   if len(t):yield t
 def get_router_selection(self,batch,step,layer):return pa.Table.from_batches(self.stream(batch,step,layer))
 def get_expert_dispatch(self,batch,step,layer):return pa.Table.from_batches(self.stream(batch,step,layer,True))
 def groups(self,batch,step,layer):
  if not 0<=step<16 or not 0<=layer<48:raise ValueError('step or layer')
  i=(self.batches.index(batch)*16+step)*48+layer
  return self.calls[self.offset[i]:self.offset[i+1]]
 def get_gpu_operator_shape(self,batch,step,op,m=0):
  b,l=self.schema['protocol']['cases'][batch[:2]]
  return ('Decode' if step else 'Prefill',op,0 if m else b,0 if m else (1 if step else l),m)
 def build_layer_task_graph(self,batch,step,layer=None):
  B,L=self.schema['protocol']['cases'][batch[:2]];N=B if step else B*L
  nodes=[];edges=[]
  def add(typ,op,m=0,**kwargs):
   i=len(nodes)
   node=dict(id=i,type=typ,op=op,layer=l,**kwargs)
   if typ=='GPUOperatorTask':node['shape']=self.get_gpu_operator_shape(batch,step,op,m)
   if i:edges.append((i-1,i))
   nodes.append(node)
  def gpu(op,m=0,**kw):add('GPUOperatorTask',op,m,**kw)
  def comm(op,**kw):add('CommunicationTask',op,grade='SENSITIVITY_ONLY',**kw)
  l=-1
  if layer is None:gpu('Embedding');gpu('PositionEmbedding')
  for l in range(48) if layer is None else [layer]:
   for op in ['RMSNorm','Q','K','V','QNorm','KNorm','RoPE']:gpu(op)
   if not step:gpu('SDPA');gpu('AttentionOutput');gpu('KVExport')
   gpu('QKVToATT' if step else 'KVToATT')
   comm('GPU_to_ATT')
   ctx=[self.kv[batch[:2],l,u] for u in range(B)]
   add('MemoryRequest','KVAppend' if step else 'KVWrite',contexts=ctx,positions=L+step,owner='ATT')
   if step:
    add('AttentionTask','GQA',contexts=ctx);comm('ATT_to_GPU');gpu('AttentionReturnCast')
   for op in ['O','ResidualAdd','RMSNorm','Router','RouterSoftmax','TopK','RouterWeightCast','DispatchIndices','Gather']:gpu(op)
   groups=self.groups(batch,step,l)
   for c in (0,1):
    for _,_,_,order,e,n,cold in groups[groups[:,6]==c]:
     tag,p=self.loc[l,int(e)]
     if (tag=='cold')!=bool(cold):raise ValueError('placement mismatch')
     info=dict(expert=int(e),order=int(order),rows=int(n),stack=int(p['stack_id']))
     if cold:
      gpu('ColdInputCast',int(n),**info);comm('GPU_to_EXP',**info)
      add('ExpertTask','GateUpDown',ecg=p['ecg_uid'],**info);comm('EXP_to_GPU',**info)
      gpu('ExpertReturnCast',int(n),**info)
     else:gpu('HotExpert',int(n),**info)
   gpu('RouterWeightWiden');gpu('Scatter');gpu('WeightedCombine',slots=N*8);gpu('ResidualAdd')
  if layer is None:
   l=48;gpu('FinalNorm' if step else 'RMSNorm');gpu('LMHead');gpu('Sampling')
  return dict(type='SystemTask',batch=batch,step=step,phase='DECODE' if step else 'PREFILL',layer=layer,nodes=nodes,DependencyEdge=edges)
 def validate_task_dependencies(self,g):
  a=g['nodes'];edges=g['DependencyEdge']
  if len(edges)!=len(a)-1 or any(tuple(t)!=(i,i+1) for i,t in enumerate(edges)) or any(x['id']!=i for i,x in enumerate(a)):raise ValueError('dependency')
  # Rebuild required producer order from the immutable call index, including per-expert return and scatter.
  ref=self.build_layer_task_graph(g['batch'],g['step'],g['layer'])
  if g['phase']!=ref['phase'] or len(ref['nodes'])!=len(a):raise ValueError('graph scope')
  for x,y in zip(a,ref['nodes']):
   if 'shape' in x:x=dict(x,shape=tuple(x['shape']))
   if x!=y:raise ValueError('missing or reordered operation')
  from itertools import groupby
  for l,group in groupby(a,key=lambda x:x['layer']):
   seq=list(group)
   if l in (-1,48):continue
   ops=[x['op'] for x in seq]
   if ops[-3:]!=['Scatter','WeightedCombine','ResidualAdd'] or ops.index('Router')<ops.index('O'):raise ValueError('barrier')
   jobs=[x for x in seq if x['op'] in ('HotExpert','GateUpDown')]
   if sum(x['rows'] for x in jobs)!=seq[-2]['slots'] or sorted(x['order'] for x in jobs)!=list(range(len(jobs))):raise ValueError('fan-in')
  return True
