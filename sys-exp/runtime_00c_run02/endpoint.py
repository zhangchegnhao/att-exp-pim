from common02 import *
import struct
from workload_adapter import Workload
# 64-byte logical record. GPU offsets address a fixed case-specific allocation.
fields="uid batch step layer expert stack slice ecg request token slot input_offset result_offset count row group_order".split()
fmt=struct.Struct('<16I')
def pack(args):
 b=fmt.pack(*args)
 assert fmt.unpack(b)==tuple(args) and len(b)==64
 return b
class Slot:
 def __init__(self):
  self.live=None;self.next=0;self.fragment=None;self.history=[];self.busy=0
 def event(self,name):
  n=0 if self.fragment is None else self.fragment[2]
  self.history.append(dict(event=name,credit=int(self.live is not None),resident_B=(96 if self.live else 0)+n,inflight=int(bool(n)),consumed_input_B=self.i,returned_B=self.o,running=self.busy))
 def request(self,d):
  if self.live:return False
  require(fmt.unpack(d)[0]==self.next,'duplicate/order')
  self.live=d;self.i=self.o=self.busy=0;self.event('grant');return True
 def send(self,path,off,size):
  require(self.live and self.fragment is None,'overlap')
  require((path=='D' and not self.busy and off==self.i<4096 and size==512) or (path=='E' and self.busy and off==self.o<8192 and size==256),'phase or size')
  self.fragment=(path,off,size);self.event(path+' offer')
 def ack(self,f):
  require(f and f==self.fragment,'ACK mismatch')
  if f[0]=='D':self.i+=f[2]
  else:self.o+=f[2]
  self.fragment=None;self.event(f[0]+' consume')
 def compute(self):
  require(self.live and self.i==4096 and not self.busy,'incomplete')
  self.busy=1;self.event('PU ownership')
 def finish(self):
  require(self.live and self.o==8192 and not self.fragment,'premature completion')
  ans=fmt.unpack(self.live);self.live=None;self.busy=0;self.next+=1;self.event('final ACK');return ans
 def row(self,consume=None):
  for path,n,k in [('D',4096,512),('E',8192,256)]:
   for off in range(0,n,k):
    self.send(path,off,k);self.ack((path,off,k))
   if consume:consume(path,n)
   if path=='D':self.compute()
  return self.finish()
def audit():
 a=data('native_I0');s=data('native_worker_storage');t=data('native_gather')
 assert all(x['peak_B']==x['capacity_B'] and not int(x['final_B']) for x in s)
 assert all([x['event'] for x in a if int(x['bank_id'])==i]==['input_reserved','input_received','input_done'] for i in range(4))
 out=[r for r in t if r['operation']=='output_collection']
 assert len(out)==32 and all(int(x['payload_bytes'])==256 for x in out) and t[0]['payload_bytes']=='4096'
 assert max(int(x['cycle']) for x in a)<min(int(x['start_cycle']) for x in out)
 assert 4*2112==int(next(r for r in rows(Z/'exp_die_resource_breakdown.csv') if r['component']=='endpoint')['each_B'])
 b=[dict(scope='BG'+str(i),storage='partition '+str(k),capacity_B=512,address='logical only',port='BG 16 B/tick half duplex; SRAM port unknown',candidate=('E2 fragment','E2 descriptor [0,64) + header [64,96)')[k] if i==0 and k<2 else 'reserved fanout/collection',verified_rebind=False) for i in range(4) for k in range(4)]
 b.extend(dict(scope='BG'+str(i),storage='Gather',capacity_B=64,candidate='reserved') for i in range(4))
 b.extend(dict(scope='ECG worker '+x['bank'],storage=x['store'],capacity_B=x['capacity_B'],candidate='private, live in PU',peak_B=x['peak_B']) for x in s)
 write('exp_endpoint_storage_binding.csv',b)
 save('exp_endpoint_storage_audit.json',dict(sources=['experiments/run_ecg.py:97-103','expert_sim/computing_group.py:Fabric','expert_sim/simulator.py','expert_sim/input_supply.py:release','1B/exp_die_resource_breakdown.csv','native_I0.csv','native_worker_storage.csv','native_gather.csv'],per_slice_B=8448,per_BG='4 x 512 + 64 Gather',inter_BG='16 B/tick serial; BG0 collection root',ECGs='4 share one slice, no physical waiting depth assigned',address='No linear SRAM address or external DMA ports specified',input='Original atomic broadcast, then four private I0 copies, no partial commit proof',output='32 collections of 4 x 64 B; callback frees PU slots, no external ACK',private='Z, activation and both outputs reach capacity. L32 weight FIFO 256 B/worker dedicated.',software='deque, traces, task objects and UID sets excluded'))
 save('exp_endpoint_capacity_validation.json',dict(decision='NO_GO',hardware_credit=None,E1=dict(ideal_B=8256,aligned_with_header_B=8288,excluding_gather_B=8192,even_pooled_short_B=96,reason='no pooling, ports or full gather sink'),E2=dict(payload_B=512,active_B=608,slot_reservation_B=1024,fit='conditional geometry only',blocked='partition reuse, I0 partial load and delayed output ACK not demonstrated'),E3='no spare proven accessible private store',bounds=[dict(condition=label,extra_B=n,increment_die_area_fraction=area(n)) for label,n in [('ideal direct stream; ports and logic excluded',0),('pooled E1 excluding Gather',96),('BG0 pooled atomic input plus control',2144),('BG0 pooled full output plus control',6240),('BG0 512B partitions full output+control',6656)]],area_basis='1B SRAM cells per 8-slice die, no routing or port costs. No hardware added.'))
def tests():
 audit()
 d=pack((0,)*16);q=Slot();assert q.request(d)
 q.send('D',0,512)
 assert reject(q.send,'E',0,256) and reject(q.ack,('D',512,512)) and reject(q.compute) and reject(q.finish)
 q.ack(q.fragment);assert reject(q.ack,('D',0,512)) and reject(q.send,'D',512,1024) and reject(q.send,'E',0,256)
 q=Slot();assert q.request(d)
 for i in range(1,4):assert not q.request(pack([1]+[0]*6+[i]+[0]*8))
 q.row();assert reject(q.request,d) and reject(q.finish)
 write('exp_buffer_lifetime.csv',q.history)
 for i in range(1,4):
  assert q.request(pack([i]+[0]*6+[i]+[0]*8)) and q.row()[7]==i
 w=Workload(FINAL,SRCGPU);results=[]
 for batch in ['K1-00','K6-00']:
  bi=w.batches.index(batch)
  if bi==0:l,e,n=0,35,46
  else:
   groups=np.vstack([w.groups(batch,0,i) for i in range(48)])
   g=groups[groups[:,6]==1];_,_,l,order,e,n,_=map(int,g[np.argmax(g[:,5])]);assert n==2226
  x=next(a for a in w.get_expert_dispatch(batch,0,l).to_pylist() if a['expert_id']==e)
  assert x['cold'] and x['expert_token_count']==n
  _,p=w.loc[l,e];q=Slot();returns=[];retry=0
  def desc(i):return pack([i,bi,0,l,e,*[int(p[k+'_id']) for k in ['stack','slice','ecg']],x['request_index'][i],x['original_token_indices'][i],x['topk_slot'][i],4096*i,8192*i,n,i,x['dispatch_order']])
  for i in range(n):
   q.history.clear();assert q.request(desc(i))
   if i+1<n:assert not q.request(desc(i+1));retry+=1
   a=q.row();returns.append((a[9],a[10]))
   assert not q.live and q.next==i+1 and max(r['resident_B'] for r in q.history)==608
  assert returns==list(zip(x['scatter_indices'],x['topk_slot'])) and len(set(returns))==n
  results.append(dict(batch=batch,layer=l,expert=e,ecg=p['ecg_uid'],gpu_pending_peak=n,approved_total=n,approved_peak=1,ecg_wait_peak=0,running_peak=1,inflight_peak=1,endpoint_peak_B=608,reserved_slots_B=1024,pending_result_peak_B=256,acks=n,fragment_acks=40*n,retries=retry,final_occupied_B=0,scatter_sha256=hashlib.sha256(np.asarray(returns,'<i4').tobytes()).hexdigest()))
 write('exp_endpoint_high_watermark.csv',results)
 save('exp_buffer_reuse_tests.json',dict(status='PASS',scope='finite E2 state transitions only, tagged bytes, no numerical computation',cases=results,negative_rejected=['overlap','wrong ACK','early compute','premature credit','duplicate ACK','oversize','early output','duplicate task','duplicate completion'],shared_ecg_order=[0,1,2,3]))
 save('exp_credit_protocol_v2.json',dict(grade='candidate only',descriptor_16_little_endian_uint32=fields,scope='workload-local UID and relative offsets, placement via immutable layer/expert, request ordinal via batch; weights stay on GPU',descriptor_B=64,aligned_control_B=32,header='one 32B envelope reused after consume, counters/flags logical; D carries 16 descriptor B on each of first 4 fragments, header includes sequence, path, offset, length. Ports and ACK encoding unverified',gpu='lazy descriptors in Normal credit page, pending indices in permutation_pair, source in cold FP16 contiguous, return in expert_result_FP32_envelope',task_credit=1,fragments_per_row=[8,32],release='after final GPU consume',physical_window=None))
if __name__=='__main__':tests()
