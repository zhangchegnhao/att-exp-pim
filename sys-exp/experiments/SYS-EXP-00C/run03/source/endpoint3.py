from contract import *
from workload_adapter import Workload
import ctypes as ct
def load_stream():
 f=ct.CDLL(str(TMP/'stream.so')).replay
 f.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_char_p,ct.c_uint32,ct.c_uint32]
 return f
stream=load_stream()
DESC=struct.Struct('<16I')
HEAD=struct.Struct('<4I16s')
class Endpoint:
 def __init__(self,k,stack,sl):
  self.kind=k;self.st=stack;self.sl=sl
  a,b=SIZE[k];self.seg=b//32
  self.mem=bytearray(a+b+4096);m=memoryview(self.mem)
  self.ptr=ct.addressof(ct.c_ubyte.from_buffer(self.mem));self.fragments=0
  self.rx,self.tx,self.meta=m[:a],m[a:a+b],m[a+b:]
  self.stage=self.meta[192:704];self.latch=self.meta[704:1216]
  self.state='FREE';self.uid=-1;self.peak=Counter();self.issued=self.released=0
 def grant(self,desc,size):
  if self.state!='FREE':return False
  uid,_,_,_,_,st,sl,g,*_=DESC.unpack(desc)
  require(uid>self.uid and (st,sl)==(self.st,self.sl) and g<4 and size in ((4096,) if self.kind=='EXP' else (10240,16384)),'grant')
  self.uid=uid;self.issued+=1;self.n=size;self.off=self.mask=0;self.state='RX';self.meta[:64]=bytes(64);self.held=None
  return True
 def receive(self,h,payload):
  uid,path,off,n,extra=HEAD.unpack(h)
  require(self.state=='RX' and uid==self.uid and path==ord('D' if self.kind=='EXP' else 'B') and off==self.off and n==512==len(payload) and off+n<=self.n,'input offset/header')
  self.meta[64:96]=h;self.stage[:]=payload;self.rx[off:off+n]=self.stage
  if off<2048:self.meta[off//32:off//32+16]=extra
  self.off+=n
  if self.off==self.n:self.state='FULL'
 def submit(self,d):
  require(self.state=='FULL' and self.meta[:64]==d,'incomplete or tag')
  self.state='LOCAL'
  return self.rx[:self.n].toreadonly()
 def consumed(self,uid,visible):
  require(uid==self.uid and self.state=='LOCAL' and visible,'I0 or local visibility')
  self.off=0
  if self.n==16384:self.state='VISIBLE'
  else:self.state='OUTPUT'
 def offer(self,i,buf):
  require(self.state=='OUTPUT' and self.held is None and 0<=i<32 and not self.mask>>i&1 and len(buf)==self.seg,'busy/overwrite')
  self.latch[:self.seg]=buf;self.held=i
 def commit(self,i):
  require(self.held==i and self.state=='OUTPUT','producer ACK')
  if self.kind=='EXP':
   for worker in range(4):
    offset=worker*2048+64*i
    self.tx[offset:offset+64]=self.latch[worker*64:worker*64+64]
  else:self.tx[i*self.seg:(i+1)*self.seg]=self.latch[:self.seg]
  self.mask|=1<<i;self.held=None
  if self.mask==0xffffffff:self.state='RETURN'
 def emit(self,uid,off):
  require(self.state=='RETURN' and off==self.off and uid==self.uid,'return offset')
  self.stage[:]=self.tx[off:off+512];self.off+=512
  if self.off==len(self.tx):self.state='WAIT_ACK'
  return HEAD.pack(uid,ord('E' if self.kind=='EXP' else 'C'),off,512,bytes(16)),self.stage.toreadonly()
 def ack(self,uid,dst):
  require(uid==self.uid and self.state in ('WAIT_ACK','VISIBLE') and DESC.unpack_from(self.meta)[12]==dst,'stale or early ACK')
  self.state='FREE';self.released+=1
 def run(self,d,payload,result):
  n=len(payload);assert self.grant(d,n)
  k=ord('D' if self.kind=='EXP' else 'B')
  for i in range(0,n,512):
   self.receive(HEAD.pack(self.uid,k,i,512,d[i//32:i//32+16]),payload[i:i+512])
  assert self.submit(d)==payload
  self.consumed(self.uid,True)
  if result is not None:
   for i in reversed(range(32)):
    block=b''.join(result[j*2048+i*64:j*2048+i*64+64] for j in range(4)) if self.kind=='EXP' else result[i*self.seg:(i+1)*self.seg]
    self.offer(i,block);self.commit(i)
   for off in range(0,len(self.tx),512):
    h,b=self.emit(self.uid,off)
    assert HEAD.unpack(h)[:4]==(self.uid,ord('E' if k==68 else 'C'),off,512) and b==result[off:off+512]
  self.ack(self.uid,DESC.unpack(d)[12])
 def compact(self,d,n,dst):
  # Macro-step around C++ per-fragment transactions. Identical descriptor,
  # address bounds, visibility and credit checks. No tensor residency on host.
  assert self.grant(d,n)
  count=stream(self.ptr,len(self.mem),d,n,dst)
  assert count==(n+(len(self.tx) if n!=16384 else 0))//512
  self.fragments+=count
  self.off=n;self.state='FULL'
  self.submit(d);self.consumed(self.uid,True)
  if n!=16384:
   assert self.state=='OUTPUT' and self.seg*32==len(self.tx)
   self.mask=0xffffffff;self.state='RETURN';self.off=len(self.tx);self.state='WAIT_ACK'
  self.ack(self.uid,dst)
def negative(k):
 sl=1 if k=='ATT' else 3
 q=Endpoint(k,0,sl);n=10240 if sl==1 else 4096;d=DESC.pack(1,0,0,0,0,0,sl,*([0]*9))
 assert q.grant(d,n) and not q.grant(d,n)
 path=ord('B' if sl==1 else 'D')
 def put(i):q.receive(HEAD.pack(1,path,i,512,d[i//32:i//32+16]),bytes(512))
 reject(put,512);put(0);reject(put,0);reject(q.submit,d)
 for i in range(512,n,512):put(i)
 q.submit(d);reject(q.consumed,1,False);q.consumed(1,True)
 for i in range(32):
  b=bytes([i+1])*q.seg;q.offer(i,b);reject(q.offer,i,b);reject(q.commit,i+1);q.commit(i)
  if k=='EXP':assert all(q.tx[j*2048+64*i:j*2048+64*(i+1)]==b[:64] for j in range(4))
  else:assert q.tx[i*q.seg:(i+1)*q.seg]==b
  reject(q.offer,i,b)
 reject(q.ack,1,0);reject(q.emit,1,512)
 for i in range(0,len(q.tx),512):q.emit(1,i)
 for _ in range(17):assert not q.grant(d,n)
 reject(q.ack,0,0);reject(q.ack,1,1);q.ack(1,0);reject(q.ack,1,0);reject(q.grant,d,n)
 assert q.released==q.issued==1
 return dict(status='PASS',blocked_credit_requests=18,segments=32,negative=['offset','incomplete','duplicate','invisible','holding port','wrong producer ACK','TX full','early GPU release','stale ACK','wrong scatter','replayed uid'])
def numeric():
 rng=np.random.default_rng(321);checks=[];q=Endpoint('ATT',0,1)
 for uid,L in enumerate((32,33,513,2063)):
  x=rng.standard_normal((32,128)).astype('f2');k,v=rng.standard_normal((2,4,L,128)).astype('f2')
  packet=x.tobytes()+k[:,-1].tobytes()+v[:,-1].tobytes()
  def run(x,k,v):
   score=np.einsum('hnd,htd->hnt',x.reshape(4,8,128).astype('f4'),k.astype('f4'))/np.sqrt(np.float32(128))
   z=np.exp(score-score.max(-1,keepdims=True));return np.einsum('hnt,htd->hnd',z/z.sum(-1,keepdims=True),v.astype('f4')).reshape(32,128)
  ref=run(x,k,v);d=DESC.pack(uid,0,0,0,0,0,1,*([0]*9))
  q.run(d,packet,ref.tobytes())
  assert q.rx[:10240]==packet
  a=np.frombuffer(q.rx,dtype='f2',count=5120);k[:,-1]=a[4096:4608].reshape(4,128);v[:,-1]=a[4608:].reshape(4,128)
  y=[]
  for h,xh in enumerate(a[:4096].reshape(32,128)):
   w=k[h//8].astype(float)@xh.astype(float)/math.sqrt(128);w=np.exp(w-max(w));y.append((w/w.sum())@v[h//8].astype(float))
  got=np.frombuffer(q.tx,dtype='f4').reshape(32,128);err=float(np.max(abs(got-y)));assert err<1e-5
  checks.append(dict(L=L,max_abs=err,output_B=got.nbytes))
 save('synthetic_gqa.json',dict(status='PASS',scope='CPU synthetic FP32 grouped GQA through TX vs per-head FP64 from RX. No model weights or PU numerical fidelity claim',cases=checks))
def main():
 for k in SIZE:save(k.lower()+'_endpoint_backpressure_tests.json',negative(k))
 numeric()
 w=Workload(FINAL,SRCGPU);checks=[]
 assert int(w.calls[w.calls[:,6]==1,5].max())==2903
 for b,l,e,n in [('K1-00',0,35,1),('K1-00',0,35,46),('K6-00',31,26,2226),('K6-02',10,50,2903)]:
  r=next(x for x in w.get_expert_dispatch(b,0,l).to_pylist() if x['expert_id']==e)
  assert r['cold'] and (n==1 or r['expert_token_count']==n)
  p=w.loc[l,e][1];st,sl,g=[int(p[z+'_id']) for z in ('stack','slice','ecg')]
  q=Endpoint('EXP',st,sl);h=hashlib.sha256();seen=set()
  for i in range(n):
   tok=r['original_token_indices'][i];slot=r['topk_slot'][i];assert (tok,slot) not in seen and r['scatter_indices'][i]==tok
   d=DESC.pack(i,w.batches.index(b),0,l,e,st,sl,g,r['request_index'][i],tok,slot,i*4096,i*8192,n,i,r['dispatch_order'])
   x=hashlib.shake_256(d).digest(12288);q.run(d,x[:4096],x[4096:]);h.update(q.tx);seen.add((tok,slot))
  assert q.released==n==len(seen)
  checks.append(dict(batch=b,layer=l,expert=e,ecg=p['ecg_uid'],rows=n,returned=n,sha256=h.hexdigest(),peak_B=len(q.mem),fragments=n*24))
 # same endpoint, change ECG without disturbing the previous row
 q=Endpoint('EXP',0,3)
 for i in range(4):q.run(DESC.pack(i,0,0,0,0,0,3,i,*([0]*8)),bytes([i])*4096,bytes([i])*8192)
 save('exp_tagged_protocol.json',dict(status='PASS',cases=checks,ecg_switches=3))
 a=Endpoint('ATT',0,1);p=hashlib.shake_256(b'page').digest(16384);a.run(DESC.pack(1,0,0,0,0,0,1,*([0]*9)),p,None)
 assert a.rx==p
 save('att_tagged_protocol.json',dict(status='PASS',page_bytes=16384,only_after_local_completion=True))
if __name__=='__main__':main()
