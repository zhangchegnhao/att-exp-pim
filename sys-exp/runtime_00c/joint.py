"""Independent integration fixture, not a timed model layer."""
from cutil import *
from native_att import run
from native_exp import group
from gpu_adapter import GPUModel
def fixture(m,link,w,step,l):
 lut=rows(Q/'gpu_latency_lookup_table_final.csv');gpu=GPUModel(lut,True)
 def issue(op):
  r=next(r for r in lut if r['operator_name']==op and r['phase']=='Decode' and (r['batch_size']=='1' if op!='ExpertReturnCast' else r['expert_token_count']=='1'))
  m.complete(r['point'], 'GPU','GPU_EXEC',m.now+round(gpu.command(r).duration_ns*1000),op)
 issue('AttentionReturnCast');issue('O')
 x,=[x for x in w.get_expert_dispatch('K1-00',step,l).to_pylist() if x['cold']]
 group(m,link,w,x);issue('ExpertReturnCast')
a,b,c,d=run('K1-00',[0],[0],6,fixture)
save('joint_fixture.json',dict(status='PASS',scope='L1 independent prepared inputs: B/ATT/C/cast/O and D/EXP/E/cast. Router and hot producers not modeled here. No layer latency.',**d))
