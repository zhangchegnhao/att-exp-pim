import ctypes as ct
import core,multi_stack_runtime as ms
from cutil import TMP
def activate():
 core.T=TMP/'fastbuild';ms.TMP=TMP/'fastinstances'
 core.Domain.batch=batch
def batch(self,ops,at=None):
 if at is None:at=self.now
 f=core.lib.pack_batch
 L=ct.c_longlong;ptr=ct.POINTER(L)
 f.argtypes=[ptr,ct.c_int,L,ptr];f.restype=ct.c_int
 n=len(ops)
 arg=(L*(4*n))(*(int(x) for op in ops for x in op));dst=(L*(16*n))()
 ret=f(arg,n,at,dst)
 if ret==-1:raise ValueError('route, mask or alignment')
 if ret==-2:raise TimeoutError(self.name)
 assert ret==n
 keys=core.fields+['poll_ps'];out=[dict(zip(keys,dst[16*i:16*i+16])) for i in range(n)]
 for r in out:
  assert r['generated_ps']<=r['accepted_ps']<r['issue_ps']<=r['start_ps']<r['end_ps']<=r['visible_ps']<=r['poll_ps']<=self.now and r['bank']==r['address']>>24
 return out
