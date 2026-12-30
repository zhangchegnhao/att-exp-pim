"""Use distinct shared object inodes for the C++ singleton. Calls serialized in one Python thread."""
from cutil import *
from fractions import Fraction
from framework import Command,EventEngine
import core,simulate,ctypes as ct
import expert_sim.memory.local_streaming_backend as local
class Stacks:
 def __init__(self):
  self.d=[];self.libs=[];self.bases=[];self.uids=set();self.now=0
  self.engine=EventEngine([f'S{s}' for s in range(6)]+['GPU','link'],'00C')
  self.last=None
  src=core.T/'bridge/ramulator_bridge/libdie.so';template=core.lib
  for st in range(6):
   base=TMP/Q.name/('stack'+str(st));f=base/'ramulator_bridge/libdie.so';f.parent.mkdir(exist_ok=True,parents=True)
   if not f.exists():shutil.copyfile(src,f)
   assert sha(f)==sha(src)
   lib=ct.CDLL(str(f))
   for key in 'device submit advance_to clock_ps receive version exp_attach counters timing limits'.split():
    dst=getattr(lib,key);old=getattr(template,key);dst.argtypes=old.argtypes;dst.restype=old.restype
   self.libs.append(lib);self.bases.append(base);self.select(st)
   self.d.append(simulate.DieDomain('S'+str(st),'reference'))
  assert len(set(x.handle for x in self.d))==6
 def select(self,st):
  core.lib=simulate.lib=self.libs[st];local.BASE=self.bases[st]
  if st<len(self.d):return self.d[st]
 def advance_global_time(self,t):
  if type(t)!=int or t<self.now:raise ValueError('clock')
  for st in range(6):
   d=self.select(st)
   if d.now>t:raise ValueError('domain ahead')
   d.advance(t)
  self.now=t
 def issue(self,uid,st,opcode,end,name,parents=None):
  if uid in self.uids:raise ValueError('duplicate')
  self.uids.add(uid);par=([self.last] if self.last else []) if parents is None else parents
  res=f'S{st}' if type(st)==int else st
  begin=max([self.engine.free[res]]+[self.engine.done[p] for p in par])
  cmd=Command(opcode,res,(res,),Fraction(end,1000)-begin,name,scope='00C')
  e=self.engine.issue(uid,cmd,par,[],0,0);self.last=uid
  assert e['finish_time_ns']*1000==end
  return e
 def complete(self,uid,st,opcode,end,name):
  e=self.issue(uid,st,opcode,end,name);assert e['start_time_ns']*1000==self.now
  self.advance_global_time(end);self.select(st) if type(st)==int else None
 def probe(self,st,uid,ops):
  if uid in self.uids:raise ValueError('duplicate')
  d=self.select(st);out=d.batch(ops,self.now)
  self.complete(uid,st,'MEM_WRITE' if ops[0][2] else 'MEM_READ',d.now,'isolated')
  return out
 def results(self):return [self.select(i).drain() for i in range(6)]
 def timeline(self):
  return [dict(uid=e['event_id'],device=e['target_device'],action=e['operator_type'],start_ps=int(e['start_time_ns']*1000),end_ps=int(e['finish_time_ns']*1000)) for e in self.engine.events]
def test():
 m=Stacks();records=[]
 # Independent releases on six domains at the same timestamp. No stage reinitialization.
 for st in range(6):
  d=m.select(st);r=d.single(0,0,st in (0,2))
  assert d.recv(r['uid']) is None
  m.issue('start'+str(st),st,'MEM_READ' if not r['wr'] else 'MEM_WRITE',d.now,'normal diagnostics',[])
  records.append(dict(stack=st,global_uid=f"{st}/{r['uid']}",**r))
 assert len({r['global_uid'] for r in records})==6
 end=max(r['poll_ps'] for r in records)
 m.advance_global_time(end)
 assert [lib.version(0) for lib in m.libs]==[1,0,1,0,0,0]
 slow=max(range(6),key=lambda s:records[s]['poll_ps']);m.last='start'+str(slow)
 d=m.select(0);assert core.lib.state(0)==0
 last=d.stats()['ACT'];r=m.probe(0,'hit',[(0,32,False,32),(0,0,False,32)])
 assert d.stats()['ACT']==last and r[-1]['version']==1 and d.recv(r[-1]['uid']) is None
 assert reject(m.probe,0,'hit',[]) and reject(m.advance_global_time,0)
 v=m.probe(0,'conflict',[(0,1024,False,32)])[0];assert d.stats()['PRE']>0
 state=d.stats();m.probe(0,'shared',[(0,32*(i%32),False,32) for i in range(40)]+[(1,1<<28,False,32),(2,3<<28,False,32)])
 a=d.drain();assert a['rejected']>0 and a['peak_per_channel']==d.depth
 b=m.probe(0,'independent',[(0,0,False,32),(0,1<<30,False,32)])
 assert b[0]['accepted_ps']==b[1]['accepted_ps'] and b[0]['address']>>30!=b[1]['address']>>30
 ck=d.ck;ref=d.times['nREFI']*ck
 goal=(m.now//ref+2)*ref-ck*10
 m.complete('idle','GPU','WAIT',goal,'advance to refresh boundary')
 r=m.probe(0,'local_refresh',[(1,(1<<28)+32*i,False,32) for i in range(40)])
 m.complete('settle','GPU','WAIT',m.now+2*ref,'drain refresh interval')
 stats=m.results();assert all(s['refresh']>0 and s['pending']==0 for s in stats)
 assert m.libs[0].version(0)==1 and stats[0]['internal_access']==42
 assert core.M['pu_ps']==2000 and core.PARAM['pu_ps']==1000 and ck==769
 cross=[]
 for ps in [r[0]['visible_ps'],r[-1]['visible_ps'],m.now]:
  for period in [769,1000,2000]:
   w=align(ps,period);assert ps<=w<ps+period and w%period==0
   cross.append(dict(arrival_ps=ps,period_ps=period,wake_ps=w))
 m.engine.validate(len(m.uids))
 save('persistent_dram_state_tests.json',dict(status='PASS',first=records,hit_version=1,row_hit_no_ACT=True,conflict=v,duplicate_rejected=True,second_poll_empty=True,version_after_refresh=m.libs[0].version(0)))
 save('refresh_and_resource_tests.json',dict(status='PASS',native=stats,interval_ps=ref,first=r[0],last=r[-1],two_channels=b,queue_limit=d.depth))
 save('global_clock_validation.json',dict(status='PASS',physical_time_ps=m.now,domains=[lib.clock_ps() for lib in m.libs],cross=cross))
 save('multi_stack_timing_validation.json',dict(status='PASS',scope='native diagnostics, no GPU billing',domains=6,tests=['persistence','two and six stack independence','refresh','PIM and Normal','controller rejection','independent channels','clock','UID','poll once'],timeline=m.timeline()))
if __name__=='__main__':test()
