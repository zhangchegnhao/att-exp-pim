"""No CUDA unless --execute is given. Shapes and indices are immutable inputs."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent
F=json.loads((P/'fixtures.json').read_text())
def inputs(r,d):
 op=r['operator'];B,L,M=[int(r[k]) for k in ('B','L','expert_m')];n=B*L
 key=f'{B}_{L}';bf=torch.bfloat16
 def rand(*shape):return torch.randn(shape,device=d).to(bf)
 if op=='DispatchIndices':
  x=torch.tensor(np.load(P/(key+'.npy')),device=d,dtype=torch.long) if key in F['traces'] else torch.rand(n,128,device=d).topk(8).indices
  def fn():
   expert,slot,tok=torch.nn.functional.one_hot(x,128).permute(2,1,0).nonzero(as_tuple=True)
   fwd=tok*8+slot
   inv=torch.empty_like(fwd);inv.scatter_(0,fwd,torch.arange(fwd.numel(),device=d))
   return fwd,inv
  def check(z):
   fwd,inv=z;seq=torch.arange(n*8,device=d)
   assert torch.equal(fwd[inv],seq) and torch.equal(inv[fwd],seq)
   assert torch.equal(fwd,torch.argsort(x.flatten()*(8*n)+(seq%8)*n+seq//8))
  return fn,check,[x]
 if op=='PositionEmbedding':
  base=F['traces'].get(key,{}).get('position',0)
  x=torch.arange(base,base+L,device=d,dtype=torch.float32)
  freq=1/(1000000.**(torch.arange(0,128,2,device=d).float()/128))
  def fn():
   y=x[:,None]*freq[None,:];y=torch.cat([y,y],-1)[None]
   return y.cos().to(bf),y.sin().to(bf)
  def check(z):
   ref=torch.outer(x,freq).repeat(1,2)[None]
   for a,b in zip(z,(ref.cos(),ref.sin())):assert a.dtype==bf and torch.equal(a,b.to(bf))
  return fn,check,[x,freq]
 if op=='KVToATT':
  k,v=rand(B,4,L,128),rand(B,4,L,128);assert L%32==0
  def fn():
   y=torch.empty(B,L//32,4,2,4096,device=d,dtype=torch.float16)
   y[:,:,:,0].view(B,L//32,4,32,128).copy_(k.view(B,4,-1,32,128).transpose(1,2))
   y[:,:,:,1].view(B,L//32,4,2,128,16).copy_(v.view(B,4,-1,2,16,128).permute(0,2,1,3,5,4))
   return y,
  def check(z):
   y,=z
   assert y.dtype==torch.float16 and torch.equal(y[:,:,:,0].transpose(1,2).reshape_as(k),k.half())
   assert torch.equal(y[:,:,:,1].reshape(B,-1,4,2,128,16).permute(0,2,1,3,5,4).reshape_as(v),v.half())
  return fn,check,[k,v]
 if op=='QKVToATT':
  a=[rand(B,1,h,128).transpose(1,2) for h in [32,4,4]]
  def fn():
   out=torch.empty(B,5120,dtype=torch.float16,device=d)
   for sl,x in zip(out.split([4096,512,512],1),a):sl.copy_(x.view(B,-1))
   return out,
  def check(z):assert z[0].dtype==torch.float16 and torch.equal(z[0],torch.cat([x.flatten(1) for x in a],1).half())
  return fn,check,a
 if op=='ColdInputCast':x=rand(M,2048);dt=torch.float16
 else:
  assert op in ('RouterWeightCast','RouterWeightWiden')
  x=torch.randn(n,8,device=d).softmax(1);dt=bf
  if op=='RouterWeightWiden':x=x.to(bf);dt=torch.float32
 def check(z):
  assert z[0].dtype==dt and torch.equal(z[0].cpu(),x.cpu().to(dt))
 return lambda:(x.to(dt),),check,[x]
def validate(r,device):
 fn,check,src=inputs(r,device);z=fn();check(z)
 assert all(x.is_contiguous() and torch.isfinite(x).all() for x in z)
 if r['split']=='target':
  assert sum(x.numel()*x.element_size() for x in src)==int(r['logical_read_B'])
  assert sum(x.numel()*x.element_size() for x in z)==int(r['logical_write_B'])
 def shape(x):return [list(x.shape),list(x.stride()),str(x.dtype)]
 return fn,dict(inputs=list(map(shape,src)),outputs=list(map(shape,z)),checksum=sum(float(x.double().sum()) for x in z))
@torch.inference_mode()
def main():
 a=argparse.ArgumentParser();a.add_argument('--execute',action='store_true');a.add_argument('--out',type=Path);a.add_argument('--set',choices=['targets','holdout'],default='targets');a.add_argument('--operator');args=a.parse_args()
 torch.manual_seed(321);torch.set_num_threads(1)
 rows=list(csv.DictReader(open(P/(args.set+'.csv'))))
 assert len(rows)==(1304 if args.set=='targets' else 7)
 if args.operator:rows=[r for r in rows if r['operator']==args.operator]
 assert rows
 if not args.execute:
  for r in rows:validate(r,'cpu')
  print(json.dumps(dict(status='CPU_CHECK_ONLY',passed=len(rows),operators=sorted(set(r['operator'] for r in rows)))))
  return
 cu=torch.cuda;assert args.out and cu.is_available() and 'A100-SXM4-80GB' in cu.get_device_name()
 with args.out.open('x') as file:
  for r in rows:
   fn,meta=validate(r,'cuda')
   for i in range(20):fn()
   cu.synchronize();cu.reset_peak_memory_stats();start=cu.memory_allocated()
   a,b=[cu.Event(enable_timing=True) for _ in range(2)]
   pairs=[]
   for i in range(100):
    t=time.perf_counter_ns();a.record();out=fn();b.record();cu.synchronize();wall=time.perf_counter_ns()-t
    pairs.append([a.elapsed_time(b)*1e6,wall]);del out
   print(json.dumps(dict(**meta,record=r,torch=torch.__version__,cuda=torch.version.cuda,gpu=cu.get_device_name(),peak_delta_B=cu.max_memory_allocated()-start,raw_cuda_wall_ns=pairs,p50_p95_ns=np.percentile(pairs,[50,95],axis=0).tolist())),file=file,flush=True)
if __name__=='__main__':main()
