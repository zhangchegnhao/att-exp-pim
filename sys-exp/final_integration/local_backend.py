from simulate import DieDomain
from core import lib,PARAM,fixture,T
from att_port import Context,Local,InitializeAttDRAM,AttDRAMWorkload,A
from experiments.run_phase_b import simulate,tasks
from expert_die_sim.placement import Residency,topology
import expert_sim.memory.local_streaming_backend as local
import json,csv,os
from pathlib import Path
from collections import Counter
out=Path(os.environ['OUT'])
def save(n,x):(out/n).write_text(json.dumps(x,indent=2)+'\n')
def rows(n):
 with open(out/n) as f:return list(csv.DictReader(f))
cold=[x for x in rows('cold_expert_placement.csv') if x['stack_id']=='0' and x['slice_id']=='3']
assert len(cold)==16
local.BASE=T/'bridge'
tested=[]
for group in json.loads((out/'local_examples.json').read_text()):
 e=group['expert_id'];n=group['expert_token_count'];assert group['layer_id']==0 and n<=16
 jobs=tasks([[e]]*n,[0]*n)
 for job,tok in zip(jobs,group['original_token_indices'],strict=True):job.update(token_id=tok,input_id=f'0/{tok}')
 params,_=fixture(n);placement=Residency(params,topology(16,4),[((0,int(r['expert_id'])),int(r['ecg_id'])) for r in cold])
 d=DieDomain('real_exp','reference');base=d.base[2]
 for x in cold:
  r=placement.rows[0,int(x['expert_id'])]
  for key in ['gate_weight_addresses','up_weight_addresses','down_weight_addresses']:assert [base+a for a in r[key]]==json.loads(x[key])
 lib.exp_attach(base,0)
 world,k=simulate(params,placement,jobs);end=max(r['end'] for r in world.records)
 d.advance(end*PARAM['pu_ps']);stats=d.drain()
 assert stats['completed']==k['returned']==world.expected==294912*n and not stats['external_B']
 assert k['allocated_peak_bytes']<=params['fifo']==256 and k['macs']==4718592*n and not any(world.waiting)
 assert [r['token_id'] for r in world.records]==group['scatter_indices']
 assert all(r['output_bytes']==8192 and r['ecg_id']==placement.rows[0,e]['ecg_id'] for r in world.records)
 tested.append(dict(group=group,records=world.records,cycles=end,macs=k['macs'],fifo_peak=k['allocated_peak_bytes'],weight_B=stats['internal_B'],returned=k['returned'],operations=Counter(x['operation'] for x in world.fabric.trace)))
 print(group['batch_id'],n,end,flush=True)
assert {('DECODE',1),('DECODE',2),('PREFILL',2)}<={(r['group']['phase'],r['group']['expert_token_count']) for r in tested}
save('exp_real_workload_local_validation.json',dict(status='PASS',scope='S0 slice 3 layer 0 isolated full nonempty expert calls, simultaneous local admission, no link',tests=tested,outer_limit_fixture=16,native_queue='unbounded deque, hardware credits NOT_VALIDATED'))
att=[]
for case in ['K1','K2']:
 x=next(r for r in rows('workload_token_inventory.csv') if r['batch_id']==case+'-00' and r['step']=='1')
 length=int(x['context'])-1
 d=DieDomain('real_att','reference');ctx=Context(d)
 a=ctx.dev=InitializeAttDRAM(AttDRAMWorkload(32,4,length),A,{'capacity':d.bounds[1]},fast=False)
 a.AllocateKVCache();ctx.mem=a.d=a.buf.d=Local(d,a.h,d.base[1])
 z,raw=ctx.task(append=True)
 spans=[r for r in rows('kv_cache_mapping.csv') if r['kv_context_id']==case+'.R0.L0']
 assert len(spans)==8 and a.w.length==length+1 and a.strategy=='Extended-M6' and z['vtb_bypass']>0 and not z['pending']
 for _,h,k,b,off in a.plan.extents:
  r=next(r for r in spans if int(r['kv_head'])==h and int(r['block_first'])==k%2)
  assert int(r['start'])+16384*(k//2)==d.base[1]+(b<<24)+off
 assert all(any(int(r['start'])<=v['address']<int(r['stop']) for r in spans) for v in raw)
 ctx.release(True);assert not a.buf.active and a.phase=='closed'
 att.append(dict(input=x,summary=z,blocks=len(a.plan.extents),address_checks=len(raw),drained=True,heads=[32,4]))
 print(case,z,flush=True)
save('att_real_workload_local_validation.json',dict(status='PASS',scope='layer 0, first decode with reserved prompt KV, local timing only',cases=att,multi_context='NOT_VALIDATED',lifecycle='att_api_lifecycle.json'))
