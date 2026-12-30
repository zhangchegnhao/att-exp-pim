from cutil import *
import torch
def cast(x):
 if x.dtype!=torch.bfloat16 or not torch.isfinite(x).all():raise ValueError('nonfinite or non-BF16')
 y=x.half()
 if not torch.isfinite(y).all():raise ValueError('FP16 overflow')
 return y
def run():
 torch.set_num_threads(1);torch.manual_seed(2900)
 q=torch.randn(32,128).bfloat16();k=torch.randn(17,4,128).bfloat16();v=torch.randn_like(k)
 x=torch.randn(8,2048).bfloat16()
 tests=[]
 for label,a in [('Q',q),('K',k),('V',v),('EXP',x),('edge',torch.tensor([2**-25,3*2**-25,2**-24,-0.,65280.]).bfloat16())]:
  ref=a.float().numpy().astype(np.float16);b=cast(a)
  assert np.array_equal(b.numpy().view('u2'),ref.view('u2'))
  tests.append(dict(label=label,numel=a.numel(),max_error=float((a.float()-b.float()).abs().max()),bytes=b.numel()*2))
 for bad in [float('inf'),-float('inf'),float('nan'),65536.]:assert reject(cast,torch.tensor([bad]).bfloat16())
 weights=torch.full((8,),.125);weights[0]+=1/1024;orig=weights.clone()
 assert 1e-6<abs(float(weights.sum())-1)<=.006 and torch.equal(orig,weights.bfloat16().float())
 y=(cast(x).float()*.25).bfloat16().float()
 z=(y*weights[:,None]).sum(0);ref=(y.double()*orig[:,None]).sum(0).float()
 err=float((z-ref).abs().max());assert err<=1e-6 and torch.equal(weights,orig)
 save('pim_wire_format_spec.yaml',dict(native='BF16',ATT='Layout D FP16 Q/K/V and KV, FP32 reduction and return',EXP='FP16 input and deployed weights, FP32 accumulation and return',logical_B=dict(Q=8192,K=1024,V=1024,ATT_out=16384,EXP_in=4096,EXP_out=8192),basis=['1B att_die_resource_breakdown.csv','1B exp_die_resource_breakdown.csv','original/benchmark.py'],physical='00C protocol convention, not verified silicon encoding'))
 save('precision_conversion_policy.yaml',dict(deploy='offline cold weights only, no retained copy',GPU='cast before B/D, stage packed KV pages, return cast FP32->BF16 before O/scatter',combine='BF16 expert output widened to FP32, original weights widened exactly, FP32 sum, BF16 output',router=yaml.safe_load((FINAL/'router_weight_precision_policy.yaml').read_text()),rounding='RN ties to even, retain representable subnormals, reject nonfinite inputs and nonfinite conversion, no saturation',buffers='runtime_buffer_inventory.csv',latency='explicit GPU tasks, no zero-cost packing assumed, deployment outside inference'))
 save('precision_conversion_tests.json',dict(status='PASS',synthetic=tests,invalid_rejected=4,combine_max_error=err,unchanged=True,real_router=jf('router_weight_conservation_report')))
 save('numeric_validation_evidence_register.json',dict(FUNCTIONAL_PROTOCOL_VALIDATED='PASS',SYNTHETIC_NUMERIC_VALIDATED='PASS',REAL_MODEL_NUMERIC_VALIDATED='NOT_VALIDATED',scope='CPU casts and combine + original local arithmetic regressions, no real hidden tensors or reference weights',prior=jf('numeric_validation_evidence_register')))
if __name__=='__main__':run()
