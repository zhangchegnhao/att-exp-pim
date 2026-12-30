"""Future A100 only. Local checkpoint, no download. Capture on a separate forward."""
import argparse,json,hashlib,time
from pathlib import Path
import torch
P=Path(__file__).resolve().parent
F=json.loads((P/'fixtures.json').read_text())
def requests(path):
 needed={i for seq in F['requests'].values() for i in seq}
 data={}
 for line in path.open():
  x=json.loads(line)
  if x['request_id'] in needed:
   assert x['split']=='EVALUATION' and x['request_id'] not in data
   data[x['request_id']]=x['input_ids']
 assert set(data)==needed
 return {b:[data[i] for i in ids] for b,ids in F['requests'].items()}
def forward(m,x,cache=None):
 y=m(input_ids=x,use_cache=True,past_key_values=cache,logits_to_keep=1,return_dict=True,output_router_logits=False)
 return y.logits[:,-1].argmax(-1,keepdim=True),y.past_key_values
def one(m,x,expected):
 cu=torch.cuda;cache=None;seq=[];times=[]
 initial=x.shape[1];cu.synchronize();cu.reset_peak_memory_stats()
 for s in range(16):
  a,b=[cu.Event(enable_timing=True) for _ in range(2)];t=time.perf_counter_ns();a.record()
  x,cache=forward(m,x,cache)
  b.record();cu.synchronize();elapsed=time.perf_counter_ns()-t
  assert cache.get_seq_length()==initial+s
  times.append([elapsed/1e6,a.elapsed_time(b)]);seq.append(x.cpu())
 assert torch.cat(seq,1).tolist()==expected
 return dict(times_wall_cuda_ms=times,peak_allocated_B=cu.max_memory_allocated(),peak_reserved_B=cu.max_memory_reserved())
def capture(m,x,path):
 # One Prefill + one Decode, no hooks on the baseline measurement.
 import transformers.models.qwen3_moe.modeling_qwen3_moe as qm
 layer=m.model.layers[0];handles=[];buf={};sample={}
 def save(name):
  def fn(mod,args,out):buf[name]=out
  return fn
 def take(e):
  def fn(mod,args,out):
   if 'expert' in sample:return
   sample.update(expert=e,x=args[0][:1].detach().cpu().clone(),y=out[:1].detach().cpu().clone())
   for k in ('gate_proj','up_proj','down_proj'):sample[k]=getattr(mod,k).weight.detach().cpu()
  return fn
 for e in F['cold_layer0']:handles.append(layer.mlp.experts[e].register_forward_hook(take(e)))
 handles.append(layer.self_attn.q_norm.register_forward_hook(save('Q')))
 handles.append(m.model.rotary_emb.register_forward_hook(save('rope')))
 def before(mod,args):buf['attention']=args[0]
 handles.append(layer.self_attn.o_proj.register_forward_pre_hook(before))
 try:
  next_token,cache=forward(m,x)
  assert sample
  _,cache=forward(m,next_token,cache)
  cos,sin=buf['rope'];q=buf['Q'].view(1,1,32,128).transpose(1,2)
  q=q*cos[:,None]+qm.rotate_half(q)*sin[:,None]
  k,v=cache[0]
  assert q.shape==(1,32,1,128) and k.shape==v.shape==(1,4,513,128)
  sample.update(Q=q.cpu(),K=k.cpu(),V=v.cpu(),attention_pre_O=buf['attention'].reshape(1,32,1,128).cpu(),batch='K1-00',layer=0,revision=F['revision'])
  assert all(torch.isfinite(t).all() for t in sample.values() if torch.is_tensor(t))
  with path.open('xb') as fp:torch.save(sample,fp)
 finally:
  for h in handles:h.remove()
@torch.inference_mode()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--manifest',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--out',type=Path)
 p.add_argument('--mode',choices=['check','steady','sample'],default='check')
 a=p.parse_args();r=requests(a.manifest)
 for i,(b,ids) in enumerate(r.items()):
  assert len(ids)==[1,1,4,4,8,8][i] and all(len(x)==[512,2048][i%2] for x in ids)
 if a.mode=='check':print(json.dumps(dict(batches=list(r),requests=sum(map(len,r.values())),GPU=False)));return
 assert a.checkpoint and a.out and not a.out.exists() and 'A100-SXM4-80GB' in torch.cuda.get_device_name()
 assert hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest()==F['config_sha256']
 from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
 m=Qwen3MoeForCausalLM.from_pretrained(a.checkpoint,torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True,use_safetensors=True,attn_implementation='sdpa').eval()
 assert sum(t.numel() for t in m.parameters())==30532122624
 if a.mode=='sample':return capture(m,torch.tensor(r['K1-00'],device='cuda'),a.out)
 with a.out.open('x') as fp:
  for b,ids in r.items():
   x=torch.tensor(ids,device='cuda')
   for j in range(-2,10):
    record=one(m,x,F['generated'][b])
    if j>=0:print(json.dumps(dict(batch=b,repeat=j,torch=torch.__version__,device=torch.cuda.get_device_name(),**record)),file=fp,flush=True)
if __name__=='__main__':main()
