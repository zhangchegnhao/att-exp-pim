"""L3. Serial transactions only. No global scheduler here, timestamps come from EventEngine."""
from contract import *
from framework import EventEngine,Command
from fractions import Fraction
from functools import lru_cache
from statistics import mean
RFC=456*769
def fit():
 a=data('att_fast_train')+data('exp_fast_train')
 f={}
 for op in ('PAGE','ATT','EXP'):
  xs=[x for x in a if x['op']==op]
  def net(x):return int(x['end'])-int(x['start'])-RFC*(int(x['refresh'])//32)
  f[op+'_ACT_per_KiB']=mean(int(x['ACT'])*1024/int(x['internal_B']) for x in xs)
  if op=='ATT':
   def datafor(short):return [x for x in xs if (int(x['L'])<1000)==short]
   def point(short):
    r=datafor(short)
    return (mean(int(x['internal_B']) for x in r),mean(net(x)-int(x['drain']) for x in r))
   x,y=point(True);u,v=point(False);slope=(v-y)/(u-x)
   f.update(att_ps_B=slope,att_offset=y-x*slope,drain_ps=mean(int(x['drain']) for x in xs))
  if op=='EXP':
   for g in range(4):
    r=[x for x in xs if int(x['g'])==g]
    f['supply_gap_'+str(g)]=mean(net(x)-int(x['local_busy_ps']) for x in r)
    f['stall_cycles_'+str(g)]=round(mean(int(x['supply_cycles']) for x in r))
  if op=='PAGE':f['page_window_ps']=mean(net(x)-int(x['local_busy_ps']) for x in xs)/32
 f.update(train_keys=[x['seq'] for x in a if x['op']!='PAGE'],input_hashes={k:sha(Q/k) for k in ['att_fast_train.csv','exp_fast_train.csv']})
 save('state_aware_fit.json',f);return f
@lru_cache(None)
def overhead(op,link):
 k='EXP' if op=='EXP' else 'ATT';n={'EXP':4096,'PAGE':16384,'ATT':10240}[op]
 a,b=fees(k,n,link);c,d=(0,0) if op=='PAGE' else fees(k,SIZE[k][1],link)
 return a,b,local(k,n),c,d,CLK[k]
class State:
 def __init__(self,f,link):
  self.f=f;self.link=link;self.banks={};self.live={};self.pending=set();self.last={};self.port_free=0;self.vtb=0
 def transact(self,t,op,st,sl,g=0,slot=0,L=0,addr=0,cid='',slow=False,seed=0,seed_ps=0):
  ep=(st,sl);f=self.f
  require(ep not in self.pending and t>=self.last.get(ep,0) and self.port_free<=t and not self.vtb,'overlap: native fallback required')
  self.pending.add(ep)
  inbound,rx,copy,outbound,tx,ck=overhead(op,self.link)
  start=align(t+inbound+rx+copy,ck)+seed_ps;phase=start%REF
  if op=='EXP':
   assert 0<=g<4 and 0<=slot<6 and sl%4==3
   row=2304*slot;bank=g*4;B=4*3*786432;busy=B//32*1000
   base=busy+f['supply_gap_'+str(g)];stall=f['stall_cycles_'+str(g)]
   outrow=row+2303;ids=(bank,bank+1,bank+2,bank+3)
  else:
   assert sl%4==1 and addr%16384==0 and (addr>>28)&63==sl
   bank=addr>>24&15;row=addr>>10&16383;ids=(bank,);stall=0
   if op=='PAGE':
    B=16384;busy=512*4000;base=busy+32*f['page_window_ps'];outrow=row+15
    self.live[cid]=self.live.get(cid,0)+8
   else:
    assert op=='ATT' and self.live[cid]==L-1 and 1<=L%32<=15
    r=L%32;self.vtb=1024
    B=2048*L+(16384 if r==1 else (33-r)*1024)
    busy=B//32*4000;base=f['att_offset']+B*f['att_ps_B']+f['drain_ps']
    self.live[cid]=L;outrow=row+11
  hit=conflict=0
  for i in ids:
   key=(st,sl,i);prevrow,stamp=self.banks.get(key,(-1,-1))
   if seed:prevrow,stamp=row+seed-1,start
   if stamp//REF==start//REF and prevrow>=0:
    if prevrow==row:hit+=1
    else:conflict+=1
  # tRP, tRCD and periodic stalls. Never charge the calibrated normal TX twice.
  correction=(conflict-hit)*19*769
  wait=8192 if slow and op!='PAGE' else 0
  exposed=0 if not wait else (256 if op=='EXP' else 256*16)*ck
  work=round(base)+correction+exposed
  count=(phase+work)//(REF-RFC)
  left=max(0,RFC-phase) if start>=REF else 0
  core=align(work+count*RFC+left,ck);end=start+core;finish=end+tx+outbound
  self.port_free=finish;self.last[ep]=finish;self.vtb=0;self.pending.remove(ep)
  for i in ids:self.banks[st,sl,i]=(outrow,end)
  act=(16+count if op=='PAGE' else round(B/1024*f[op+'_ACT_per_KiB']))-hit
  pre=max(0,act-1+conflict);refresh=count*32
  return dict(t=t,start=start,end=end,finish=finish,op=op,stack=st,sl=sl,core=core,net=inbound+outbound,in_ps=inbound,out_ps=outbound,rx=rx,tx=tx,copy=copy,alignment=start-t-inbound-rx-copy-seed_ps,phase=phase,hit=hit,conflict=conflict,local_busy_ps=busy,command_busy_ps=(act*2+pre+refresh)*769,ACT=act,PRE=pre,refresh=refresh,internal_B=B,completed=B//32,stall_bank_cycles=stall,refresh_wait_ps=count*RFC+left,tx_wait_cycles=wait,tx_busy_cycles={'EXP':512,'ATT':1024,'PAGE':0}[op],exposed_wait_ps=exposed,queue_ps=0,terminal_row=outrow,last_bank=ids[-1],credit_end=0,vtb_end=0)
class Clock:
 def __init__(self):
  self.e=EventEngine(['GPU','serial']+['S'+str(s) for s in range(6)],'00C-v3');self.parent=None
 @property
 def now(self):
  return 0 if self.parent is None else int(self.e.done[self.parent]*1000)
 def issue(self,op,device,ps,l,s):
  idx=len(self.e.events)
  opcode={'EXP':'EXP_EXEC','PAGE':'MEM_WRITE','ATT':'ATT_EXEC'}.get(op,'GPU_EXEC')
  c=Command(opcode,device,('serial',device),Fraction(ps,1000),op,scope='00C-v3')
  v=self.e.issue(idx,c,[] if self.parent is None else [self.parent],[],l,s)
  assert not v['queue_time_ns'];self.parent=idx
 def check(self):return self.e.validate(len(self.e.events),serial=True)
def summary(a):
 return dict(n=len(a),mean=float(np.mean(a)),p95=float(np.percentile(a,95)),maximum=max(a))
def validate():
 f=fit();tr=[];val=[];resource=[];seq=[];cost=[];wall=time.perf_counter()
 for src in ['exp_fast_train','att_fast_train','att_fast_blind','exp_fast_blind','att_fast_extra','exp_fast_extra','mixed_fast_blind']:
  a=data(src);train='train' in src;begin=time.perf_counter()
  for name in dict.fromkeys(x['seq'] for x in a):
   r=[x for x in a if x['seq']==name];c=Clock();m=State(f,r[0]['link']);raw=0
   assert train==(name[:5] in ['K1-00','K2-00'])
   for i,x in enumerate(r):
    def get(k):return int(x.get(k) or 0)
    assert raw==get('t');raw=get('finish')
    op=x['op'];st,sl=get('stack'),get('sl');L=get('L');cid=x.get('rid')
    seed=get('seed');pre=overhead(op,m.link);gap=get('start')-align(get('t')+sum(pre[:3]),pre[-1])
    assert gap==0 or seed
    addr=get('addr') if op=='PAGE' else ((sl<<28)+(12<<24)+((L//32)//2)*16384)
    if seed:assert set(list(map(int,x['initial'].split(',')))[get('g')*4:get('g')*4+4])=={get('slot')*2304+seed-1}
    z=m.transact(c.now,op,st,sl,get('g'),get('slot'),L,addr,cid,x['mode']=='slow',seed,gap)
    c.issue(op,'S'+str(st),z['finish']-z['t'],0,i);assert c.now==z['finish']
    assert get('internal_B')==z['internal_B'] and get('completed')==z['completed']
    actual=get('end')-get('start');span=raw-get('t')
    key=dict(sequence=name,ordinal=i,op=op,link=m.link,mode=x['mode'])
    (tr if train else val).append(dict(**key,L=L,ecg=get('g'),slot=get('slot'),actual_ps=actual,model_ps=z['core'],abs_pct=abs(z['core']/actual-1)*100,transaction_pct=abs((c.now-z['t'])/span-1)*100,initial_hit=z['hit'],initial_conflict=z['conflict'],phase=z['phase'],physical_B=z['internal_B'],end_row=z['terminal_row']))
    if not train:
     seq.append(dict(**key,actual_end=raw,model_end=c.now,drift_ps=c.now-raw,cumulative_pct=abs(c.now/raw-1)*100,order_preserved=c.parent==i))
     for k in ['local_busy_ps','command_busy_ps','tx_busy_cycles','tx_wait_cycles','ACT','PRE','refresh','queue_ps']:
      ref=get(k);err=abs(z[k]-ref)
      resource.append(dict(**key,resource=k,native=ref,model=z[k],abs_diff=err,abs_pct=100*err/ref if ref else 'NA'))
   c.check()
  cost.append(dict(source=src,tasks=len(a),native_s=j(src+'_cost')['seconds'],L3_with_checks_s=time.perf_counter()-begin))
 write('state_aware_calibration.csv',tr);write('state_aware_independent_validation.csv',val);write('resource_timing_validation.csv',resource);write('sequential_error_validation.csv',seq);write('local_simulation_cost.csv',cost)
 stats={op:{k:summary([x[k] for x in val if op in ('all',x['op'])]) for k in ('abs_pct','transaction_pct')} for op in ('all','PAGE','ATT','EXP')}
 res={k:dict(sum_abs_error=sum(x['abs_diff'] for x in resource if x['resource']==k),native_sum=sum(x['native'] for x in resource if x['resource']==k)) for k in set(x['resource'] for x in resource)}
 for z in res.values():z['weighted_abs_pct']=100*z['sum_abs_error']/z['native_sum'] if z['native_sum'] else None
 drift=summary([x['cumulative_pct'] for x in seq])
 passed=all(v['mean']<=5 and v['p95']<=10 for u in stats.values() for v in u.values()) and drift['mean']<=5 and drift['p95']<=10 and all(x['order_preserved'] for x in seq) and res['queue_ps']['sum_abs_error']==0
 save('fast_system_mode_readiness.json',dict(decision='CONDITIONAL_GO' if passed else 'NO_GO',passed=passed,targets_pct=[5,10],calibration=len(tr),independent=len(val),stats=stats,resources=res,cumulative=drift,order_preserved=True,scope='drained serial candidate only, not PIPE-EXP. No open row exactness. Zero queue under strict blocking.',fallback=['concurrency','queued link','persistent VTB','noncanonical geometry','other lengths or architecture','exact per-bank state']))
 print(stats,drift,res)
if __name__=='__main__':validate()
