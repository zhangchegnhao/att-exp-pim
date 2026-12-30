"""CPU test vectors only. No simulated address or storage inferred from host arrays."""
from endpoint import *
def run():
 w=Workload(FINAL,SRCGPU);out=[]
 for info in j('exp_buffer_reuse_tests')['cases']+[j('maximum_protocol_test')]:
  name,l,e=[info[k] for k in ('batch','layer','expert')]
  x=next(x for x in w.get_expert_dispatch(name,0,l).to_pylist() if x['expert_id']==e)
  n=x['expert_token_count'];_,p=w.loc[l,e]
  q=Slot();sent=hashlib.sha256();received=hashlib.sha256()
  src=hashlib.sha256();sink=hashlib.sha256()
  marks=set();buf=bytearray(512);ctrl=bytearray(512)
  for i in range(n):
   t=x['original_token_indices'][i];k=x['topk_slot'][i]
   d=pack([i,w.batches.index(name),0,l,e,*[int(p[z+'_id']) for z in ['stack','slice','ecg']],x['request_index'][i],t,k,i*4096,i*8192,n,i,x['dispatch_order']])
   assert q.request(d)
   # Host test generator keyed by row, token, slot, direction and byte offset.
   for path,size,stride in [('D',4096,512),('E',8192,256)]:
    ref=hashlib.shake_256(d+path.encode()).digest(size)
    (sent if path=='D' else src).update(ref)
    for off in range(0,size,stride):
     q.send(path,off,stride)
     index=off//stride;part=d[16*index:16*index+16] if path=='D' and index<4 else bytes(16)
     ctrl[64:96]=struct.pack('<4I16s',i,ord(path),off,stride,part)
     buf[:stride]=ref[off:off+stride]
     row,direction,at,length,extra=struct.unpack_from('<4I16s',ctrl,64)
     assert row==i and len(ctrl)==len(buf)==512
     if direction==ord('D') and index<4:ctrl[16*index:16*index+16]=extra
     if path=='E':assert ctrl[:64]==d and (t,k) not in marks
     assert buf[:length]==ref[at:at+length]
     (received if path=='D' else sink).update(buf[:length])
     q.ack((chr(direction),at,length))
    if path=='D':
     assert ctrl[:64]==d;q.compute()
   ans=q.finish();assert x['scatter_indices'][i]==ans[9] and ans[10]==k
   marks.add((t,k));q.history.clear()
  assert len(marks)==q.next==n and sent.digest()==received.digest() and src.digest()==sink.digest()
  out.append(dict(batch=name,layer=l,expert=e,rows=n,input_B=n*4096,output_B=n*8192,fragments=n*40,verified_input_sha256=sent.hexdigest(),verified_output_sha256=src.hexdigest(),scope='CPU tagged bytes, no model arithmetic, no I0 port inference'))
 write('tagged_fragment_roundtrip.csv',out)
if __name__=='__main__':run()
