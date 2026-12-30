from common02 import *
import native_att as na,att_port

class Watch(att_port.Run):
 def __init__(self,*args,**kw):
  super().__init__(*args,**kw)
  self.epoch=len(events)
  for g in self.groups:
   old=g.log
   def observe(j,event,t,duration,*args,old=old,**kw):
    if event=='QUERY_UNICAST':queries.append(dict(epoch=self.epoch,bank=j.bank.id,base=j.base,cycle=t,bytes=kw['payload']))
    return old(j,event,t,duration,*args,**kw)
   g.log=observe
 def emit(self,t,event,state=None,**fields):
  if event in ('CREDIT_ALLOCATE','CREDIT_FREE') and fields.get('pool')=='output_slot':
   slots.append(dict(epoch=self.epoch,cycle=t,event=event,slot=fields['slot']))
  if event in ('NORMALIZATION_START','NORMALIZATION_COMPLETE','FINAL_OUTPUT_READY'):events.append(dict(epoch=self.epoch,cycle=t,event=event,head=state.desc.head))
  return super().emit(t,event,state,**fields)
def main():
 global events,queries,slots
 events=[];queries=[];slots=[];att_port.Run=Watch
 m=na.Stacks();r=next(r for r in csvf('kv_cache_mapping') if r['kv_context_id']=='K1.R0.L0' and r['block_first']=='0')
 st=int(r['stack_id']);d=m.select(st);a=int(r['start'])%(1<<34)
 assert a+16384<=int(r['stop'])%(1<<34)
 valid=set();rec=[]
 def publish():require(len(valid)==512,'partial page')
 for i in range(512):
  addr=a+32*i;lib=m.libs[st];assert lib.version(addr)==0
  uid=lib.submit(1,addr,1,d.now,i,32);assert uid>0
  assert not d.recv(uid) and reject(publish)
  while True:
   assert not lib.version(addr)
   d.advance((d.now//d.ck+1)*d.ck)
   z=d.recv(uid)
   if z:break
  assert z['visible_ps']<=d.now and lib.version(addr)==1 and z['address']==addr
  valid.add(i);rec.append(z)
 publish();m.complete('page',st,'MEM_WRITE',d.now,'A1')
 rd=m.probe(st,'read',[(1,a+i*32,False,32) for i in range(512)])
 assert all(x['version']==1 and x['issue_ps']>=y['visible_ps'] for x,y in zip(rd,rec,strict=True))
 write('att_page_writes.csv',rec)
 save('att_streaming_kv_tests.json',dict(status='PASS',scope='A1 local S0 32B writes, no external sink assumed',page=r,write_lines=len(rec),readbacks=len(rd),partial_publication_rejected=512,version=1,stats=m.results()))
 z=na.run('K3-00',[0,2],[])
 save('native_contexts.json',z)
 write('att_output_events.csv',events);write('att_queries.csv',queries)
 write('att_credits.csv',slots)
 print(len(events),len(queries),queries[:2])
if __name__=='__main__':main()
