from common02 import *
import native_exp as ne, experiments.run_phase_b as b
class Watch(b.Die):
 def observe(self,s):
  super().observe(s)
  h=[r for bank in s.banks for r in bank.storage["input"].trace]
  mac=[]
  for bank in range(4):
   for op in ['Gate','Up','Down']:
    active=[e for e in s.events if e['resource']=='MAC' and e['operation']==op and e['bank_id']==bank]
    lo=min(x['start_cycle'] for x in active);hi=max(x['end_cycle'] for x in active)
    if op!='Down':assert int(h[bank*3+1]['cycle'])<=lo<hi<=int(h[bank*3+2]['cycle'])
    mac.append(dict(bank=bank,op=op,first=lo,last=hi,MACs=sum(e['useful_macs'] for e in active)))
  assert sum(x['MACs'] for x in mac)==4718592
  write('native_mac_lifetime.csv',mac)
  write("native_I0.csv",h); write("native_gather.csv",s.comms)
  write('native_worker_storage.csv',[dict(bank=i,store=k,capacity_B=v.capacity,peak_B=v.peak_allocated,final_B=v.allocated+v.reserved) for i,bank in enumerate(s.banks) for k,v in bank.storage.items()])
if __name__=='__main__':
 b.Die=Watch
 m=ne.Stacks();w=ne.Workload(FINAL,SRCGPU)
 x=next(a for a in w.get_expert_dispatch('K1-00',0,0).to_pylist() if a['expert_id']==35)
 for key in ['original_token_indices','scatter_indices','topk_slot']:x[key]=x[key][:1]
 x.update(expert_token_count=1)
 save('native_exp_row.json',ne.group(m,ne.Link(m),w,x))
