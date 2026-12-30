from pu import *
v.core.T=TMP/'measurebuild'
ms.TMP=TMP/'instrumented'
u=Native('K3-01','cycle-meter');m=Waves(u);results=[]
for idx in range(4):
 ref=[r for r in data('pu_detail') if r['group']=='A' and int(r['wave'])==idx]
 jobs=[dict(op='EXP',wave=idx,group='A',case=r['case'],slow=r['case']=='late',**{k:int(r[k]) for k in ('lane','layer','st','sl','g','slot','expert','token')}) for r in ref]
 out=m.wave(jobs);u.close(out)
 for x,r in zip(out,ref,strict=True):
  for k in ['start','end','ack','final','mac_cycles','supply_cycles','ACT','PRE','refresh','local_busy_ps','completed','internal_B','tx_wait_cycles']:assert str(x[k])==r[k]
  values=(ct.c_longlong*32)();u.m.libs[x['lane']].get_profile(values)
  assert sum(values[16:19])==x['mac_cycles'] and values[19]==x['supply_cycles']
  core=x['core']//1000
  active=sum(values[i] for i in range(16) if i&1);starve=sum(values[i] for i in range(16) if i&2 and not i&1)
  both=sum(values[i] for i in range(16) if i&2 and i&1)
  assert core>=sum(values[:16])>=active+starve
  results.append(dict(wave=idx,case=x['case'],ecg=x['g'],expert=x['expert'],slice=x['sl'],core_ns=core,any_MAC_ns=active,no_MAC_wait_weight_ns=starve,other_ns=core-active-starve,MAC_and_other_bank_wait_ns=both,gate_bank_cycles=values[16],up_bank_cycles=values[17],down_bank_cycles=values[18],sum_starved_bank_cycles=values[19],**{'mask_'+str(i):values[i] for i in range(16)}))
m.check();write('native_cycle_decomposition.csv',results)
