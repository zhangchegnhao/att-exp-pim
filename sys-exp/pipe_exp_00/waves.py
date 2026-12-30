from model3 import *
A3,PX,FZ=[Path(os.environ[k]) for k in ('A3','PX','FZ')]
FIT=read(A3/'state_aware_fit.json')
GRADE='EXPLORATORY_CONDITIONAL_MODEL_RESULT'
def endpoint(x):return (x['st'],x['sl'])
def channel(x):return x['st'],x['sl']//4
def dev(x):return 'S%d.C%d'%channel(x)
def kind(x):return 'EXP' if x['op']=='EXP' else 'ATT'
def args(x):return {k:x[k] for k in ['g','slot','L','addr','cid','slow'] if k in x}
class Waves:
 """Fixed barrier composition. EventEngine alone issues events, integer ps on its ns API."""
 def __init__(self,backend=None,start=0):
  self.engine=EventEngine(['GPU','wire','control']+['S%d.C%d'%(i,h) for i in range(6) for h in range(16)],'PIPE00')
  self.t=0;self.parents=[];self.backend=backend
  self.states=defaultdict(lambda:State(FIT,'reference'));self.n=0;self.live=set()
  if start:self.issue('WAIT','control',start)
 def issue(self,op,res,ps,par=None):
  e=self.engine;self.n+=1
  code={'PAGE':'MEM_WRITE','EXP':'EXP_EXEC','ATT':'ATT_EXEC','GPU':'GPU_EXEC','WAIT':'WAIT'}.get(op,'DATA_TRANSFER')
  z=e.issue(self.n,Command(code,res,(res,),Fraction(ps,1000),op,scope='PIPE00'),self.parents if par is None else par,[],getattr(self,'layer',0),getattr(self,'step',0))
  assert not z['queue_time_ns'] and z['start_time_ns']*1000==self.t
  end=int(z['finish_time_ns']*1000)
  if par is None:self.t=end;self.parents=[self.n]
  return end
 def check(self):
  assert not self.live and self.engine.validate(self.n) and max(self.engine.done.values())*1000==self.t
 def wave(self,jobs):
  assert 1<=len(jobs)<=2 and len(set(channel(x) for x in jobs))==len(jobs) and len({x['op'] for x in jobs})==1
  op=jobs[0]['op'];a,b,c,d,f,ck=overhead(op,'reference');origin=self.t;out=[]
  for x in jobs:
   ep=endpoint(x);assert ep not in self.live;self.live.add(ep)
   grant=self.t;self.issue('RX','wire',a+b+c)
   out.append(dict(**x,origin=origin,grant=grant,input_ready=self.t,wire_in=a,wire_out=d,pei_in=b+c,pei_out=f))
  gap=(-self.t)%ck
  if gap:self.issue('WAIT','control',gap)
  start=self.t;par=self.parents;ends=[]
  for x in out:
   if self.backend:r=self.backend.run(x,start)
   else:
    # Virtual local origin only, ingress/egress already booked on the shared wire.
    r=self.states[channel(x)].transact(start-a-b-c,op,*endpoint(x),**args(x))
    assert r['start']==start and r['net']==a+d and not r['queue_ps']
   end=self.issue(op,dev(x),r['core'],par)
   x.update(start=start,end=end,**{k:v for k,v in r.items() if k not in ('start','end','finish','t','op','stack','sl')})
   ends.append(end)
  self.parents=list(range(self.n-len(jobs)+1,self.n+1));self.t=max(ends)
  if self.backend:self.backend.join(out,self.t)
  for x in out:
   x.update(join=max(ends),return_start=self.t)
   if d:self.issue('TX','wire',d+f)
   x.update(ack=self.t if d else x['end'],release=self.t,barrier_wait=max(ends)-x['end'])
   self.live.remove(endpoint(x))
  for x in out:x.update(wave_end=self.t,align=gap)
  return out
