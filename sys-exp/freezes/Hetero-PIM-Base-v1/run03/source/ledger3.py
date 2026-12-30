from contract import *
import gzip
def audit():
 log=[];seen=set()
 for r in data('baseline_resource_statistics_v3'):
  b=r['batch'];prev=0;step=-1;num=Counter();clocks=Counter();top=Counter();credit=0
  with gzip.open(Q/(b+'_intervals.csv.gz'),'rt') as f:
   lines=csv.reader(f);header=next(lines)
   for i,v in enumerate(lines):
    assert len(v)==len(header) and int(v[0])==i
    s=int(v[1]);l=int(v[3]);op=v[4];t,p,q,end=map(int,v[8:12])
    assert t==prev and t<=p<q<=end and s in (step,step+1)
    prev=end;step=s;clocks[s]+=end-t
    if op in ('PAGE','ATT','EXP'):
     assert p-t==sum(int(v[k]) for k in (12,14,16))+(p-t-sum(int(v[k]) for k in (12,14,16)))%CLK['EXP' if op=='EXP' else 'ATT']
     assert end-q==int(v[13])+int(v[15])
     assert 0<=int(v[5])<6 and int(v[6])%4==(3 if op=='EXP' else 1)
     assert p%REF==int(v[27]);assert int(v[19])>0
     num[op]+=1;num[op+'_B']+=int(v[19]);credit+=end-t
     num['wire']+=int(v[12])+int(v[13])
    else:
     assert v[5]=='GPU' and (p,q)==(t,end)
     num['GPU']+=end-t;num['gpu_ops']+=1
     if op=='WeightedCombine':top[s]+=1
  assert len(top)==16 and set(top.values())=={48} and step==15 and i+1==int(r['events'])
  assert prev==int(r['total_ps']) and credit==int(r['credit_hold']) and len(clocks)==16
  for k,n in num.items():assert int(r[k+'_count' if k in ('EXP','PAGE','ATT') else k])==n
  ref=next(x for x in data('baseline_timing_results_v3') if x['batch']==b)
  assert all(round(float(ref[f'decode_{s:02d}_ms' if s else 'TTFT_ms'])*1e9)==n for s,n in clocks.items())
  assert int(r['GPU'])==sum(int(r[k]) for k in ['SCAN','EXACT_LOOKUP','INTERPOLATED'])
  assert int(r['fragments'])*544==int(next(x for x in data('functional_batches_v3') if x['batch']==b)['wire_B'])
  log.append(dict(batch=b,events=i+1,barriers=sum(top.values()),steps=len(clocks),total_ps=prev,intervals_sha256=sha(Q/(b+'_intervals.csv.gz'))))
 save('independent_ledger_validation.json',dict(status='PASS',events=sum(x['events'] for x in log),batches=log))
if __name__=='__main__':audit()
