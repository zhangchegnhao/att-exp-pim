"""Run outside immutable batch: python benchmark.py /new/output [--cuda] [--match REGEX]."""
import argparse,csv,ctypes,importlib.metadata,itertools,json,math,os,re,statistics,subprocess,time
from pathlib import Path
import torch
import torch.nn.functional as F
def dump(f,obj):f.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def write(f,items):
    with f.open('w',newline='') as fp:
        w=csv.DictWriter(fp,list(dict.fromkeys(k for r in items for k in r)))
        w.writeheader();w.writerows(items)
def smi():
    try:
        return subprocess.run(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,memory.free,driver_version,clocks.sm,clocks.mem,power.draw,power.limit,pstate,utilization.gpu,mig.mode.current','--format=csv'],capture_output=True,text=True,timeout=10).__dict__['stdout'].strip()
    except (OSError,subprocess.TimeoutExpired):return None
def cmd(*args):
    try:
        r=subprocess.run(args,text=True,capture_output=True,timeout=10)
        return dict(code=r.returncode,stdout=r.stdout.strip(),stderr=r.stderr.strip())
    except (OSError,subprocess.TimeoutExpired) as e:return str(e)
def environment():
    versions={}
    for name in ['triton','nvidia-cublas-cu12','nvidia-cublas-cu13','nvidia-cuda-runtime-cu12','nvidia-cuda-runtime-cu13']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    avail=torch.cuda.is_available()
    data=dict(cuda_available=avail,visible_count=torch.cuda.device_count(),pytorch=torch.__version__,torch_cuda_build=torch.version.cuda,visible_env=os.getenv('CUDA_VISIBLE_DEVICES'),nodes=[str(x) for x in Path('/dev').glob('nvidia*')],gpu_query=smi(),driver_mig_processes=cmd('nvidia-smi','-q'),counters=cmd('ncu','--query-metrics'),versions=versions,fp16=None,bf16=None,cuBLAS=None,cuBLASLt=None,runtime=None,device=None,free_B=None,status='AVAILABLE' if avail else 'BLOCKED')
    data['grouped_gemm_api']=hasattr(F,'grouped_mm') or hasattr(torch,'_grouped_mm')
    if avail:
        data.update(device=torch.cuda.get_device_name(),free_B=torch.cuda.mem_get_info()[0],bf16=torch.cuda.is_bf16_supported(including_emulation=False),capability=torch.cuda.get_device_capability())
        try:
            torch.ones(1,1,device='cuda',dtype=torch.float16).mm(torch.ones(1,1,device='cuda',dtype=torch.float16));data['fp16']=True
        except RuntimeError:data['fp16']=False
        for f in Path('/proc/self/maps').read_text().splitlines():
            lib=f.split()[-1]
            if not lib.startswith('/'):continue
            try:
                if '/libcudart.so' in lib:
                    t=ctypes.c_int()
                    if ctypes.CDLL(lib).cudaRuntimeGetVersion(ctypes.byref(t))==0:data['runtime']=t.value
                if '/libcublasLt.so' in lib:data['cuBLASLt']=ctypes.CDLL(lib).cublasLtGetVersion()
                if '/libcublas.so' in lib:
                    val=ctypes.c_int()
                    if ctypes.CDLL(lib).cublasGetVersion_v2(ctypes.c_void_p(torch.cuda.current_blas_handle()),ctypes.byref(val))==0:data['cuBLAS']=val.value
            except (OSError,AttributeError):pass
    return data
def matrix():
    result=[]
    def add(op,inputs,outputs,impl,group='basic',count=0,split='train',mode='base'):
        result.append(dict(point=f'G{len(result):04}',operator_name=op,phase=phase,tensor_shapes=json.dumps(dict(inputs=inputs,outputs=outputs),separators=(',',':')),batch_size=b,sequence_length=n,expert_token_count=count,dtype=dtype,kernel_implementation=impl,group=group,split=split,mode=mode))
    for dtype in ['BF16','FP16']:
        for phase,b,n in [('Prefill',b,n) for b in (1,4,8) for n in (512,2048)]+[('Decode',b,1) for b in (1,4,8)]:
            m=b*n;h=[m,2048];a=[b,32,n,128];k=[b,4,n,128];expert=[m*8,2048]
            add('Embedding',[[m],[151936,2048]],[h],'embedding')
            for op,x in [('RMSNorm',h),('QNorm',a),('KNorm',k),('FinalNorm',[b,2048])]:add(op,[x,[x[-1]]],[x],'rms_norm')
            add('ResidualAdd',[h,h],[h],'add')
            for op,i,t in [('Q',2048,4096),('K',2048,512),('V',2048,512),('O',4096,2048),('Router',2048,128),('LMHead',2048,151936)]:
                r=b if op=='LMHead' else m
                add(op,[[r,i],[t,i]],[[r,t]],'linear')
            if n>1:add('FullLogits',[h,[151936,2048]],[[m,151936]],'linear',mode='optional_full_logits')
            add('RoPE',[a,k,[1,1,n,128],[1,1,n,128]],[a,k],'rotate_half')
            add('RouterSoftmax',[[m,128]],[[m,128]],'softmax_fp32')
            add('TopK',[[m,128]],[[m,8],[m,8]],'topk_renorm')
            add('Gather',[h,[m*8]],[expert],'index_select')
            add('Scatter',[expert,[m*8]],[expert],'index_copy')
            add('WeightedCombine',[[m,8,2048],[m,8]],[h],'weighted_sum_fp32')
            add('Sampling',[[b,151936]],[[b]],'argmax')
            if n==1:add('AttentionReturnCast',[a],[a],'from_fp32')
            if n>1:
                score=[b,32,n,n]
                for op,inp,oup,impl in [('QK',[a,k],[score],'gqa_qk'),('CausalMask',[score,[n,n]],[score],'mask'),('AttentionSoftmax',[score],[score],'softmax'),('PV',[score,k],[a],'gqa_pv'),('SDPA',[a,k,k],[a],'sdpa_gqa'),('KVExport',[k,k],[k,k],'contiguous_copy')]:
                    add(op,inp,oup,impl,'attention',mode='diagnostic' if op not in ['SDPA','KVExport'] else 'base')
        for phase in ('Decode','Prefill'):
            b=n=0
            for m in ([1,2,3,4,6,8] if phase=='Decode' else [1,2,3,4,6,8,16,32,48,64,128,256,384,512,1024,1536,2048,4096,8192,16384]):
                split='holdout' if m in (3,6,48,384,1536) else 'train'
                h=[m,2048];z=[m,768];g=[768,2048];d=[2048,768]
                for op,inp,out,impl in [('Gate',[h,g],z,'linear'),('Up',[h,g],z,'linear'),('SiLUMul',[z,z],z,'silu_mul'),('Down',[z,d],h,'linear'),('HotExpert',[h,g,g,d],h,'swiglu'),('ExpertReturnCast',[h],h,'from_fp32')]:
                    add(op,inp,[out],impl,'expert',m,split,mode='base' if op in ('HotExpert','ExpertReturnCast') else 'diagnostic')
            counts=[1,3,8] if phase=='Decode' else [1,32,512,2048]
            add('UnevenExperts',[[x,2048] for x in counts]+[g,g,d]*len(counts),[[x,2048] for x in counts],'serial_swiglu','expert',json.dumps(counts),mode='diagnostic')
        phase='Diagnostic';b=n=0
        for size in (32,1024,4096,8192,16384,1048576,3145728,9437184,16777216):
            add('DeviceCopy',[[size//2]],[[size//2]],'contiguous_copy','local')
        add('LaunchProbe',[[1]],[[1]],'one_element_add','local')
        add('SyncProbe',[],[],'synchronize','local')
    return result
def make(row,device,small=False):
    dt={'BF16':torch.bfloat16,'FP16':torch.float16}[row['dtype']]
    op=row['kernel_implementation'];spec=json.loads(row['tensor_shapes']);shapes=spec['inputs']
    def shrink(x):return [{151936:64,2048:16,4096:32,768:12,128:8,512:8}.get(n,n) for n in x] if small else x
    # Numerical smoke cases are chosen only at B=1, L=512 or small m.
    if small and op in ('sdpa_gqa','gqa_qk','gqa_pv','rotate_half'):raise ValueError('use dedicated GQA checks')
    def tensor(shape,dtype=dt):
        return torch.randn(*shrink(shape),device=device,dtype=dtype) if device!='meta' else torch.empty(shrink(shape),device=device,dtype=dtype)
    xs=[]
    for i,shape in enumerate(shapes):
        if op=='embedding' and i==0:x=torch.arange(shape[0],device=device)%64
        elif op in ('index_select','index_copy') and i==1:x=torch.randperm(shape[0],device=device)//(8 if op=='index_select' else 1)
        elif op=='mask' and i==1:x=torch.ones(shape,device=device,dtype=torch.bool).triu(1)
        else:x=tensor(shape,torch.float32 if op in ('topk_renorm','from_fp32') or (op=='weighted_sum_fp32' and i==1) else dt)
        if op in ('linear','swiglu','serial_swiglu') and i>0:x.mul_(.02)
        if op=='topk_renorm' or (op=='weighted_sum_fp32' and i==1):x=x.softmax(-1)
        xs.append(x)
    if op in ('index_copy','contiguous_copy'):dst=[torch.empty_like(x) for x in xs]
    def expert(x,g,u,d):return F.linear(F.silu(F.linear(x,g))*F.linear(x,u),d)
    def rot(x):return torch.cat((-x[...,64:],x[...,:64]),-1)
    def fn():
        if op=='synchronize':
            if device=='cuda':torch.cuda.synchronize()
            return ()
        a=xs[0]
        if op=='linear':return F.linear(*xs)
        if op=='embedding':return F.embedding(a,xs[1])
        if op=='add':return a+xs[1]
        if op=='rms_norm':return F.rms_norm(a,(a.shape[-1],),xs[1],eps=1e-6)
        if op=='rotate_half':return tuple(x*xs[2]+rot(x)*xs[3] for x in xs[:2])
        if op=='softmax_fp32':return a.softmax(-1,dtype=torch.float32)
        if op=='softmax':return a.softmax(-1)
        if op=='topk_renorm':
            w,i=a.topk(8);return w/w.sum(-1,keepdim=True),i
        if op=='index_select':return a.index_select(0,xs[1])
        if op=='index_copy':return dst[0].index_copy_(0,xs[1],a)
        if op=='weighted_sum_fp32':return (a.float()*xs[1].unsqueeze(-1)).sum(1).to(dt)
        if op=='argmax':return a.argmax(-1)
        if op=='from_fp32':return a.to(dt)
        if op=='gqa_qk':return (a@xs[1].repeat_interleave(8,1).transpose(-2,-1))/math.sqrt(128)
        if op=='mask':return a.masked_fill(xs[1],-torch.inf)
        if op=='gqa_pv':return a@xs[1].repeat_interleave(8,1)
        if op=='sdpa_gqa':return F.scaled_dot_product_attention(*xs,is_causal=True,enable_gqa=True)
        if op=='contiguous_copy':return tuple(y.copy_(x) for x,y in zip(xs,dst))
        if op=='silu_mul':return F.silu(a)*xs[1]
        if op=='swiglu':return expert(*xs)
        if op=='serial_swiglu':
            n=len(xs)//4
            return tuple(expert(xs[i],*xs[n+3*i:n+3*i+3]) for i in range(n))
        if op=='one_element_add':return a+1
        raise ValueError(op)
    return fn
def check_shapes(points):
    for r in points:
        result=make(r,'meta')()
        vals=result if isinstance(result,tuple) else (result,)
        assert [list(x.shape) for x in vals]==json.loads(r['tensor_shapes'])['outputs'],r
    torch.manual_seed(71)
    checks=[]
    for typ in ('BF16','FP16'):
        # Small real tensors, retain head count and width.
        for op in sorted({r['operator_name'] for r in points}):
            row=next(r for r in points if r['operator_name']==op and r['dtype']==typ)
            row=dict(row);spec=json.loads(row['tensor_shapes'])
            def scaled(shape):
                return [{151936:64,16384:128,8192:128,4096:64,2048:32,768:16,512:8,1024:16}.get(n,n) for n in shape]
            for k,items in spec.items():spec[k]=[scaled(x) for x in items]
            if op in ('Gather','Scatter'):spec['inputs'][-1]=[64]
            row['tensor_shapes']=json.dumps(spec)
            result=make(row,'cpu')()
            vals=result if isinstance(result,tuple) else (result,)
            assert [list(x.shape) for x in vals]==spec['outputs'],row
            assert all(not x.isnan().any() for x in vals)
            checks.append(typ+'/'+op)
        dt=torch.bfloat16 if typ=='BF16' else torch.float16
        q,k,v=[torch.randn(1,m,8,128,dtype=dt) for m in [32,4,4]]
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
        t=(q.float()@k.float().repeat_interleave(8,1).transpose(-1,-2))/math.sqrt(128)
        target=t.masked_fill(torch.ones(8,8,dtype=torch.bool).triu(1),-torch.inf).softmax(-1)@v.float().repeat_interleave(8,1)
        torch.testing.assert_close(y.float(),target,atol=.04,rtol=.04)
    return dict(status='PASS',meta_shapes=len(points),cpu_scaled=checks,sdpa_reference='causal FP32 decomposition, atol=rtol=.04',gpu_correctness='NOT_VALIDATED')
def measure(row,cache,raw):
    torch.cuda.empty_cache()
    before=smi()
    pressure=torch.empty(128*1024**2,dtype=torch.uint8,device='cuda') if cache=='eviction_proxy' else None
    base=torch.cuda.memory_allocated()
    fn=make(row,'cuda')
    for _ in range(20):fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as trace:
        fn();torch.cuda.synchronize()
    kernels=sorted({e.name for e in trace.events() if 'CUDA' in str(e.device_type)})
    allocated=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record();b.record();b.synchronize()
    ticks=[];host=[];submits=[]
    if row['operator_name']!='CausalMask':
        check=fn()
        assert all(torch.isfinite(x).all().item() for x in (check if isinstance(check,tuple) else (check,)))
        del check
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    for i in range(100):
        if pressure is not None:pressure.fill_(i)
        torch.cuda.synchronize()
        start=time.perf_counter_ns();a.record();t=time.perf_counter_ns()
        ret=fn();submit=time.perf_counter_ns()-t
        b.record();b.synchronize();wall=time.perf_counter_ns()-start
        gpu=a.elapsed_time(b)*1e6;del ret
        ticks.append(gpu);host.append(wall);submits.append(submit)
        raw.write(json.dumps(dict(point=row['point'],cache=cache,iteration=i,event_ns=gpu,host_until_sync_ns=wall,submit_ns=submit))+'\n')
    after=smi()
    sync=row['operator_name']=='SyncProbe'
    return dict(measurement_status='HOST_ONLY' if sync else 'MEASURED' if min(ticks)>0 and kernels else 'REVIEW',warmup_iterations=20,measurement_iterations=100,
        median_latency_ns=None if sync else statistics.median(ticks),mean_latency_ns=None if sync else statistics.mean(ticks),p95_latency_ns=None if sync else sorted(ticks)[94],std_latency_ns=None if sync else statistics.pstdev(ticks),
        host_median_ns=statistics.median(host),host_submit_median_ns=statistics.median(submits),kernel_names=json.dumps(kernels),before=before,after=after,
        peak_memory_bytes=torch.cuda.max_memory_allocated()-base,peak_reserved_bytes=torch.cuda.max_memory_reserved(),resident_inputs_B=allocated-base,incremental_peak_B=torch.cuda.max_memory_allocated()-allocated)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path);ap.add_argument('--cuda',action='store_true');ap.add_argument('--match',default='.*')
    args=ap.parse_args();d=args.out;d.mkdir(parents=True,exist_ok=False)
    env=environment();dump(d/'gpu_environment_manifest.json',env)
    dump(d/'gpu_measurement_environment.json',dict(**env,cuda_requested=args.cuda,event='current stream, synchronize end event, excludes explicit host wait except SyncProbe',host='record through end event synchronization',pressure='128 MiB write outside timed span, eviction not guaranteed',control='review before/after clocks, power and process inventory before selecting records'))
    pts=matrix()
    write(d/'gpu_operator_benchmark_matrix.csv',pts)
    write(d/'gpu_operator_shapes.csv',[{k:r[k] for k in ('point','operator_name','phase','dtype','tensor_shapes')} for r in pts])
    for group,name in [('expert','gpu_expert_gemm_matrix'),('attention','gpu_prefill_attention_matrix')]:write(d/(name+'.csv'),[r for r in pts if r['group']==group])
    dump(d/'gpu_benchmark_correctness.json',check_shapes(pts))
    results=[]
    with (d/'gpu_measurement_raw.jsonl').open('w') as stream,torch.inference_mode():
        for r,cache in itertools.product(pts,['steady','eviction_proxy']):
            row=dict(**r,cache=cache,gpu_device=env['device'],warmup_iterations=0,measurement_iterations=0,measurement_status='BLOCKED',reason='no CUDA' if not env['cuda_available'] else 'not selected')
            for k in 'median_latency_ns mean_latency_ns p95_latency_ns std_latency_ns peak_memory_bytes peak_reserved_bytes resident_inputs_B incremental_peak_B kernel_names host_median_ns host_submit_median_ns before after'.split():row[k]=None
            if args.cuda and env['cuda_available'] and re.search(args.match,r['point']+' '+r['operator_name']):
                if not env[r['dtype'].lower()]:row['reason']='unsupported dtype'
                else:
                    try:row.update(measure(r,cache,stream));row['reason']='review clock and interference'
                    except (RuntimeError,ValueError,MemoryError) as error:row['reason']=str(error)[:500]
            results.append(row)
    write(d/'gpu_operator_measurements.csv',results)
    write(d/'gpu_workspace_measurements.csv',[{k:r[k] for k in 'point cache dtype operator_name measurement_status resident_inputs_B peak_memory_bytes incremental_peak_B peak_reserved_bytes reason'.split()} for r in results])
    write(d/'communication_latency_measurements.csv',[r for r in results if r['group']=='local'])
    dump(d/'post_environment.json',environment())
if __name__=='__main__':main()
