from common02 import *
import time,resource,ctypes as ct
import native_exp as ne,multi_stack_runtime as ms,expert_die_sim.task_manager as tm
import core
clock=time.perf_counter_ns
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def instrument(m):
 counts=Counter();ns=Counter()
 def measure(name,fn):
  def wrapper(*a,**kw):
   t=clock();v=fn(*a,**kw);ns[name]+=clock()-t;counts[name]+=1;return v
  return wrapper
 init=tm.MeteredChannel.__init__
 def track(self,*a,**kw):
  init(self,*a,**kw)
  for k in ['stream_advance','stream_start_tagged','stream_block','stream_stats','bank_stats','read_windows','stream_destroy']:
   if hasattr(self.lib,k):setattr(self.lib,k,measure('ffi.'+k,getattr(self.lib,k)))
 tm.MeteredChannel.__init__=track
 for lib in m.libs:
  for k in ['exp_attach','advance_to','clock_ps','counters']:setattr(lib,k,measure('ffi.'+k,getattr(lib,k)))
 for obj,k in [(m.engine,'issue'),(m,'issue'),(tm.Queue,'advance'),(tm.Queue,'push'),(tm.Invocation,'complete')]:setattr(obj,k,measure(obj.__name__+'.'+k if type(obj)==type else type(obj).__name__+'.'+k,getattr(obj,k)))
 return counts,ns
def bench(mode):
 if mode=='meter':
  core.T=TMP/'meterbuild';ms.TMP=TMP/'meterinstances'
 if mode=='fast':
  core.T=TMP/'fastbuild';ms.TMP=TMP/'fastinstances'
 w=ne.Workload(FINAL,SRCGPU)
 def get(batch,l,e,n):
  x=next(a for a in w.get_expert_dispatch(batch,0,l).to_pylist() if a['expert_id']==e)
  for key in ['original_token_indices','scatter_indices','topk_slot']:x[key]=x[key][:n]
  x['expert_token_count']=n;return x
 profile=mode in ['profile','logging','plain','meter']
 cases=[get('K1-00',0,35,1)] if profile else [get('K1-00',0,35,46),get('K6-00',31,26,2)]
 m=ms.Stacks();link=ne.Link(m)
 if mode=='profile':counts,ns=instrument(m)
 f=TMP/(Q.name+'-trace.csv')
 if mode=='logging':m.libs[0].trace_exp(bytes(f))
 rows_out=[];results=[]
 for x in cases:
  u=resource.getrusage(0);t=clock()
  g=ne.group(m,link,w,x)
  if mode=='logging':m.libs[0].trace_exp(b'')
  wall=(clock()-t)*1e-9;v=resource.getrusage(0)
  n=g['returned'];cy=sum((r['finish_ps']-r['start_ps'])//1000 for r in g['records'])
  s=m.results();banks=[[lib.state(i) for i in range(1024)] for lib in m.libs]
  rows_out.append(dict(mode=mode,group=g['uid'],rows=n,wall_s=wall,cpu_s=v.ru_utime+v.ru_stime-u.ru_utime-u.ru_stime,simulated_PU_ps=cy*1000,returns=294912*n,returns_per_wall_s=294912*n/wall,PU_cycles_per_wall_s=cy/wall,engine_issues_delta=n*3,peak_RSS_KiB=v.ru_maxrss,output_blocks=v.ru_oublock-u.ru_oublock,trace_B=f.stat().st_size if mode=='logging' else 0))
  results.append(dict(group=g,domains=s,open_rows_sha256=digest(banks),clocks=[lib.clock_ps() for lib in m.libs],timeline=m.timeline(),messages=link.records.copy()))
 m.engine.validate(len(m.uids),serial=True);assert len(m.uids)==3*sum(x['rows'] for x in rows_out)
 if mode=='meter':
  counts=[]
  for st,lib in enumerate(m.libs):
   a=(ct.c_longlong*10)();lib.read_profile(a)
   counts.append(dict(stack=st,**{name:dict(ns=a[i],calls=a[i+5]) for i,name in enumerate(['add_UID','complete_poll','take_UID','advance','run_controller'])}))
  save('native_cost.json',dict(inclusive=counts,scope='timer-instrumented baseline clone; complete_poll and run_controller are inside advance. Includes clock overhead. Not a speed benchmark.'))
 if mode=='profile':
  save('callback_overhead_profile.json',dict(counts=counts,inclusive_ns=ns,scope='one row. Python to C++ selected hot calls, excluding initialization and teardown. stream_advance includes DRAM + FIFO + MAC. Timer includes ctypes. Nested times not additive. No foreign callback per weight.',ffi_calls=sum(v for k,v in counts.items() if k.startswith('ffi.')),internal_returns=294912))
 if mode=='logging':
  nbytes=f.stat().st_size;t=clock()
  with open(f,'rb') as h:assert sum(1 for _ in h)==294913
  rd=clock()-t;t=clock()
  with open(f,'rb') as h,open(f.with_suffix('.copy'),'wb') as o:
   shutil.copyfileobj(h,o);o.flush();os.fsync(o.fileno())
  wr=clock()-t;f.unlink();f.with_suffix('.copy').unlink()
  save('io_profile.json',dict(trace_B=nbytes,cached_line_scan_ns=rd,copy_and_fsync_ns=wr))
 save(mode+'_exec.json',results);write(mode+'_profile.csv',rows_out)
if __name__=='__main__':bench(sys.argv[1])
