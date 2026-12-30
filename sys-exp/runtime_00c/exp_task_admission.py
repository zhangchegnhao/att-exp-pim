from cutil import *
STAGES='GPU_pending in_flight endpoint ECG_wait executing result_held returned'.split()
class Credits:
 """One window per call. Pending rows are views of the GPU scatter permutation."""
 def __init__(self,n,depth):
  if min(n,depth)<=0:raise ValueError('size')
  self.n=n;self.depth=depth;self.head=self.tail=self.peak=self.stalls=0;self.live={};self.count=Counter()
 def take(self,i):
  if i!=self.head or i>=self.n:raise ValueError('UID')
  if len(self.live)==self.depth:
   self.stalls+=1;raise BufferError('credit')
  self.live[i]=1;self.head+=1;self.peak=max(self.peak,len(self.live));self.count[1]+=1
 def move(self,i,s):
  if self.live.get(i)!=s-1 or not 2<=s<=6:raise ValueError('state')
  if s==6:
   if i!=self.tail:raise ValueError('return order')
   del self.live[i];self.tail+=1
  else:self.live[i]=s
  self.count[s]+=1
 def windows(self):
  while self.tail<self.n:
   start=self.head
   while self.head<self.n:
    try:self.take(self.head)
    except BufferError:break
   ids=range(start,self.head)
   yield ids
   assert not self.live and self.tail==self.head
  assert all(self.count[k]==self.n for k in range(1,7))
 def execute(self,work,send,receive):
  for ids in self.windows():
   for i in ids:
    send(i);self.move(i,2);self.move(i,3)
   # Original ECG owns actual per-row service order. Observe completion in FIFO order.
   for i in work(ids):
    self.move(i,4);self.move(i,5);receive(i);self.move(i,6)
  return self
def test():
 samples=[]
 for d in conf('assumptions.yaml')['queue']['sweep']:
  c=Credits(2,d);c.take(0);reject(c.take,0);reject(c.move,0,4);reject(c.move,0,6)
  for n in [1,2,16,17,46,2226]:
   q=Credits(n,d).execute(iter,lambda i:None,lambda i:None)
   assert q.stalls==(n-1)//d and q.peak==min(n,d) and reject(q.move,0,6)
   samples.append(dict(depth=d,n=n,peak=q.peak,retried=q.stalls,returned=q.tail))
 save('exp_queue_credit_protocol.json',dict(stages=STAGES,config=conf('assumptions.yaml')['queue'],grade='ARCHITECTURAL_ASSUMPTION',scope='reserve at injection through visible return; FIFO per ECG, one active call; no hardware depth inferred',storage='GPU input views, device bounded inbox, output held through acknowledgement'))
 save('exp_backpressure_tests.json',dict(status='PASS',negative=['duplicate','invalid transition','early release','double return'],cases=samples))
if __name__=='__main__':test()
