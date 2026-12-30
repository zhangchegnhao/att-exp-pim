from common02 import *
from endpoint import Slot,pack
from workload_adapter import Workload
from system_runtime import Runtime
def run():
 r=Runtime();w=r.w;c=w.calls[w.calls[:,6]==1];totals=[]
 assert int(c[:,5].sum())==6086783
 for k in range(6):
  sub=c[c[:,0]//20==k];i,s,l,order,e,n,_=map(int,sub[np.argmax(sub[:,5])]);batch=w.batches[i//2]
  assert batch.startswith('K'+str(k+1))
  totals.append(dict(case=k+1,batch=batch,layer=l,step=s,order=order,expert=e,rows=n,all_cold_rows=int(sub[:,5].sum())))
 write('cold_group_scope.csv',totals)
 assert batch=='K6-02' and n==2903 and s==0
 r.submit_workload(batch);r.step=s;r.load_phase(s);r.base_idx=r.starts[l];r.join=np.zeros((r.B*r.L,8),bool)
 a=next(x for x in w.build_layer_task_graph(batch,s,l)['nodes'] if x['op']=='GateUpDown' and x['expert']==e)
 tok,slot,wt=r.check_group(a);tag,p=w.loc[l,e];assert tag=='cold' and len(tok)==n
 size={x['tensor']:int(x['page_B']) for x in table('runtime_memory_lifetime') if x['case']=='K6_Prefill'}
 assert size['cold FP16 contiguous']>=4096*n
 base=int(r.off[r.base_idx+order]-r.off[r.base_idx]);assert (base+n)*8192<=size['expert_result_FP32_envelope']
 q=Slot()
 def desc(t):return pack([t,i//2,s,l,e,*[int(p[k+'_id']) for k in ['stack','slice','ecg']],int(tok[t])//r.L,int(tok[t]),int(slot[t]),4096*t,(base+t)*8192,n,t,order])
 retries=0;scatter=[]
 for t in range(n):
  q.history.clear();assert q.request(desc(t))
  if t+1<n:assert not q.request(desc(t+1));retries+=1
  u=q.row();assert u[9]==tok[t] and u[10]==slot[t] and not r.join[u[9],u[10]]
  r.join[u[9],u[10]]=True;scatter.append((u[9],u[10]))
  assert max(x['resident_B'] for x in q.history)==608
 assert q.next==r.join.sum()==n and q.live is None and retries==n-1
 cls=csvf('hot_cold_classification')
 for layer in range(48):
  choices=[x for x in cls if int(x['layer_id'])==layer]
  assert Counter(x['classification'] for x in choices)=={'HOT':96,'COLD':32}
  assert all(w.loc[layer,int(x['expert_id'])][0].upper()==x['classification'] for x in choices)
 save('maximum_protocol_test.json',dict(status='PASS',scope='all-60 maximum group, protocol only, no layer timing',**totals[-1],ecg=p['ecg_uid'],retries=retries,acks=n,fragment_acks=40*n,peak_active_B=608,ending_credit_held=0,scatter_sha256=hashlib.sha256(np.asarray(scatter,'<i4').tobytes()).hexdigest(),weight_bits_sha256=hashlib.sha256(wt.tobytes()).hexdigest(),classification='all 48 layers match 96/32'))
if __name__=='__main__':run()
