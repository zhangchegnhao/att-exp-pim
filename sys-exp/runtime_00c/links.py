from cutil import *
from communication_adapter import CommunicationAdapter
from framework import Command,EventEngine
from fractions import Fraction
def fragments(size,cap=16384):
 if size<=0 or cap%32 or cap<=0:raise ValueError('length')
 for off in range(0,size,cap):yield off,min(cap,size-off)
class Link:
 def __init__(self,m):
  self.m=m;self.a=CommunicationAdapter(jf('stack_resource_registry'),conf('communication_scenarios.yaml')['reference'])
  self.ids=set();self.records=[]
 def transfer(self,uid,path,address,size,request,layer,token,target,direction=None,data=None):
  if uid in self.ids or (data is not None and len(data)!=size):raise ValueError('message')
  a=self.a;m=self.m;cfg=a.config;r=a.resolve_stack_address(address);done=0;out=bytearray()
  if path=='A' and address-r['base']+size>r['limit_offset']['reference']:raise ValueError('Normal span')
  for off,n in fragments(size,cfg['endpoint_B']):
   key=f'{uid}@{off}';a.advance_system_time(m.now)
   end=a.submit_transfer(key,path,address+(off if path=='A' else 0),n,32,direction)
   rec=a.pending[key];assert not rec['queue_ps'] and rec['start_ps']==m.now
   source,dest=('GPU',target) if rec['direction']=='to_stack' else (target,'GPU')
   par=m.last
   m.complete(key,'link','DATA_TRANSFER',end,path)
   a.advance_system_time(end);assert a.poll_completed_transfers()==[rec] and not a.poll_completed_transfers()
   assert done==off and n<=cfg['endpoint_B'];done+=n
   if data is not None:out.extend(data[off:done])
   self.records.append(dict(**rec,message=uid,offset=off,total_B=size,source=source,destination=dest,die=r['die_id'],slice=r['slice_id'],context_or_ECG=target,request=request,layer=layer,token=token,header_B=32,alignment=32,physical_payload_B=align(n,32),accept_ps=rec['arrival_ps'],visibility='visible' if done==size else 'fragment_consumed',parent=par))
  assert done==size and (data is None or out==data)
  self.ids.add(uid)
  return out
def test():
 from multi_stack_runtime import Stacks
 import gpu_adapter
 m=Stacks();link=Link(m);banks=link.a.banks
 endpoints=[r for r in banks if r['base']%(1<<28)==0]
 assert len(endpoints)==384
 lut=rows(Q/'gpu_latency_lookup_table_final.csv');model=gpu_adapter.GPUModel(lut,True)
 r=next(x for x in lut if x['operator_name']=='Embedding' and x['phase']=='Prefill' and x['batch_size']=='1' and x['sequence_length']=='512')
 m.complete('embed','GPU','GPU_EXEC',round(model.command(r).duration_ns*1000),'Embedding')
 for i,(path,addr,n,direct) in enumerate([('A',0,32,'to_gpu'),('A',0,32,'to_stack'),('B',1<<28,32779,None),('C',1<<28,16384,None),('D',3<<28,4096,None),('E',3<<28,8192,None)]):
  data=bytes(j%251 for j in range(n))
  link.transfer(str(i),path,addr,n,'probe',0,0,'probe',direct,data)
 assert reject(link.transfer,'1','B',0,1,'r',0,0,'t')
 for p,addr in [('F',3<<28),('C',0),('D',2),('A',6<<34)]:reject(link.a.can_accept_transfer,p,addr,1)
 m.engine.validate(len(m.uids),serial=True)
 cases=[]
 for scenario,cfg in conf('communication_scenarios.yaml').items():
  a=CommunicationAdapter(jf('stack_resource_registry'),cfg)
  eng=EventEngine(['port'],'test')
  def push(i,st):
   addr=(st<<34)+(1<<28);a.submit_transfer(i,'B',addr,8192,32)
   r=a.pending[i];service=sum(r[k+'_ps'] for k in ['setup','transfer','completion','sync'])
   event=eng.issue(i,Command('DATA_TRANSFER','link',('port',),Fraction(service,1000),'B',8192,8224,'test'),[],[],0,0)
   assert event['finish_time_ns']*1000==r['finish_ps'] and event['start_time_ns']*1000-r['arrival_ps']==r['queue_ps']
  for i in range(4):push(i,0)
  assert reject(push,4,0)
  for i in range(4,8):push(i,1)
  assert reject(push,8,2)
  a.advance_system_time(a.pending[0]['finish_ps']);assert len(a.poll_completed_transfers())==1
  push(8,0);a.advance_system_time(a.pending[8]['finish_ps']);assert len(a.poll_completed_transfers())==8 and not a.poll_completed_transfers()
  eng.validate(9)
  cases.append(dict(scenario=scenario,backpressure=['channel','shared GPU'],retried=True,events=len(eng.events),finish_ps=a.now,grade=cfg['grade'],service_GBs=32000/(cfg['tCK_ps']*cfg['nBL']*cfg['service_multiplier'])))
 save('communication_runtime_tests.json',dict(status='PASS',records=link.records,negative=['F','wrong kind','alignment','bounds','duplicate'],reassembly_B=32779,queue=cases,timeline=m.timeline(),GPU_source=r['point']))
 save('communication_endpoint_registry.json',dict(endpoints=endpoints,selector='slice anchor, not local weight address',one_shared_GPU=True))
 save('communication_message_schema.json',dict(fields=list(link.records[0]),examples=link.records,fragment_key='message, byte offset',visibility='consume offsets in order, terminal ACK after all fragments',functional_clock='absent, graph predecessor ordinals only'))
 save('communication_resource_map.json',dict(paths={'A':'Normal port diagnostic, both directions','B':'GPU -> ATT','C':'ATT -> GPU','D':'GPU -> EXP','E':'EXP -> GPU','F':'disabled'},shared=['GPU.shared','stack.base','channel.controller','channel.CA'],per_PC=['DQ','TSV'],per_slice=['staging','ATT S0'],per_bank=['EXP L32'],policy='strict serialization, no concurrent normal charge or native command arbitration for endpoint packets'))
 write('communication_parameter_evidence.csv',[dict(**x,basis='B3 scenarios, 32 B per nBL * multiplier, shared GPU',peak_stack_GBs=16*2*32000/(2*769),global_limit_GBs=x['service_GBs']) for x in cases])
if __name__=='__main__':test()
