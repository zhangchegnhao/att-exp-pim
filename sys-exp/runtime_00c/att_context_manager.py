from cutil import *
class Directory:
 def __init__(self,batch,requests):
  self.batch=batch;self.live={};self.busy={};self.count=Counter();self.hw=Counter();self.peak=0
  self.maps={};self.pages=defaultdict(dict);self.requests=requests
  for r in csvf('kv_cache_mapping'):
   if r['case']==batch[:2]:
    self.pages[r['kv_context_id']][int(r['kv_head']),int(r['block_first'])]=(int(r['start']),int(r['stop']))
  spans=[];descs=defaultdict(list)
  for r in csvf('kv_context_mapping'):
   if r['case']!=batch[:2]:continue
   cid=r['kv_context_id'];st=int(r['stack_id']);sl=int(r['slice_id']);off=int(r['descriptor_offset']);limit=int(r['descriptor_bytes'])
   assert off+limit<=131072
   descs[st,sl].append((off,off+limit));self.hw[st,sl]+=limit
   area=list(self.pages[cid].values());assert len(area)==8 and sorted(map(list,area))==sorted(json.loads(r['kv_address_ranges']))
   assert all(a%16384==b%16384==0 and (a>>28)==st*64+sl==(b-1)>>28 for a,b in area)
   spans+=area;self.maps[cid]=(st,sl,limit,int(r['positions']),requests[int(r['request_id'])]['request_id'],int(r['layer_id']))
  for group in [spans,*descs.values()]:
   g=sorted(group);assert all(x[1]<=y[0] for x,y in zip(g,g[1:]))
  assert len(self.maps)==48*len(requests)
 def select(self,cid,step,length,layer):
  st,sl,cap,last,rid,l=self.maps[cid]
  if (st,sl) in self.busy or layer!=l or length!=last-15+step or not 0<=step<=15:raise ValueError('selection')
  prev=self.live.get(cid)
  if (step==0)!=(prev is None) or step and prev!=(length-1,step-1,'saved'):raise ValueError('restore')
  self.busy[st,sl]=cid
  for k in ([((length-1)//32)] if step else range(math.ceil(length/32))):
   for h in range(4):
    lo,hi=self.pages[cid][h,k%2];assert lo+(k//2+1)*16384<=hi
    self.count['page_checks']+=1
  desc=408+64*math.ceil(length/32);assert desc<=cap
  self.live[cid]=(length,step,'visible');self.peak=max(self.peak,len(self.live))
  self.count['restores' if step else 'allocations']+=1
  self.count['logical_KV_write_B']+=2048*(1 if step else length)
  if step:self.count['appends']+=1
 def save_append(self,cid):
  st,sl,*_=self.maps[cid];n,s,state=self.live[cid]
  if not s or state!='visible' or self.busy.get((st,sl))!=cid:raise ValueError('append')
  self.live[cid]=(n,s,'drained');del self.busy[st,sl];self.count['pre_switch_drains']+=1
 def restore_for_compute(self,cid):
  st,sl,*_=self.maps[cid];n,s,state=self.live[cid]
  if (st,sl) in self.busy or state!='drained':raise ValueError('restore before drain')
  self.busy[st,sl]=cid;self.live[cid]=(n,s,'visible')
 def finish(self,cid,decode):
  st,sl,*_=self.maps[cid];n,s,state=self.live[cid]
  if state!='visible' or bool(s)!=decode or self.busy.get((st,sl))!=cid:raise ValueError('RAW')
  if decode:self.count['GQA']+=1;self.count['drain_barriers']+=1
  self.live[cid]=(n,s,'saved');del self.busy[st,sl]
 def release(self,cid,last=15):
  if self.live[cid][1:]!=(last,'saved'):raise ValueError('not complete')
  del self.live[cid];self.count['released']+=1
 def report(self):
  assert not self.live and not self.busy and self.count['allocations']==self.count['released']
  return dict(**self.count,contexts=self.peak,descriptor_peak_B=max(self.hw.values()),status='PASS',resident_end=0)
