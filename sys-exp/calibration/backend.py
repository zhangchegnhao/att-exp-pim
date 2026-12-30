from simulate import DieDomain
from core import lib,PARAM,fixture,T
from experiments.run_phase_b import simulate,tasks
from expert_die_sim.placement import Residency,topology
from expert_sim.mapping import make_mapping
import expert_sim.memory.local_streaming_backend as local
import json,csv,os
from pathlib import Path
from collections import Counter
out=Path(os.environ['H']);prior=Path(os.environ['PRIOR'])
def save(n,x):(out/n).write_text(json.dumps(x,indent=2)+'\n')
def rows(n):
    with (prior/n).open() as f:return list(csv.DictReader(f))
cold=[x for x in rows('cold_expert_placement.csv') if x['stack_id']=='0' and x['slice_id']=='3']
assert len(cold)==16
weights=rows('normal_weight_mapping.csv')
tests=[]
for st in range(6):
    d=DieDomain('direct','reference')
    row=next(x for x in weights if int(x['stack_id'])==st and x['role']=='HOT')
    a=int(row['start'])%(1<<34)
    assert int(row['payload_B'])>=4096
    q=d.batch([(0,a+i,False,32) for i in range(0,4096,32)])
    assert all(x['address']==a+32*i for i,x in enumerate(q))
    stats=d.drain();assert stats['external_B']==4096 and stats['pending']==0
    exp=next(x for x in rows('cold_expert_placement.csv') if int(x['stack_id'])==st)
    addr=json.loads(exp['gate_weight_addresses'])[0]%(1<<34)
    assert lib.submit(0,addr,0,0,0,32)==-1
    tests.append(dict(stack=st,hot_weight=int(row['start']),read_B=4096,local_port_span_ps=d.now,exp_weight=addr+st*(1<<34),normal_port_read_EXP='REJECTED'))
save('prefill_gpu_access_validation.json',dict(P1='BLOCKED',reason='No GPU read permission via port 0; port 2 is local EXP only',copy_budget=None,tests=tests))
# The only accepted injection here is a finite batch of two synthetic tokens.
ids=[int(x['expert_id']) for x in cold]
seq=[ids[:8],ids[4:12][::-1]]
def admit(batch,depth):
    jobs=tasks(batch,[0]*len(batch))
    if len(jobs)>depth:raise ValueError('INGRESS_FULL')
    return jobs
try:admit(seq+[seq[0]],16)
except ValueError as e:assert str(e)=='INGRESS_FULL'
else:raise AssertionError()
jobs=admit(seq,16)
params,_=fixture(len(jobs));placement=Residency(params,topology(16,4),[((0,int(r['expert_id'])),int(r['ecg_id'])) for r in cold])
d=DieDomain('P2','reference');base=d.base[2]
for x in cold:
    r=placement.rows[0,int(x['expert_id'])]
    for key in ['gate_weight_addresses','up_weight_addresses','down_weight_addresses']:
        assert [base+a for a in r[key]]==json.loads(x[key])
lib.exp_attach(base,0)
local.BASE=T/'bridge'
w,k=simulate(params,placement,jobs)
end=max(r['end'] for r in w.records)
d.advance(end*PARAM['pu_ps']);stats=d.drain()
assert stats['completed']==k['returned']==w.expected==294912*len(jobs)
assert stats['external_B']==0 and k['allocated_peak_bytes']<=params['fifo']==256
assert k['macs']==4718592*len(jobs) and k['queue_full_cycles']>0
assert all(r['output_bytes']==8192 for r in w.records)
assert len({x['ecg_id'] for x in w.records})==4 and any(x['queue_wait']>0 for x in w.records)
assert not any(w.waiting)
depth=[]
for history in w.ready_jobs:
    level=high=0
    for _,diff in history:
        level+=diff;high=max(level,high)
    assert level==0;depth.append(high)
save('p2_execution_trace.json',dict(params=params,records=w.records,dispatch=w.dispatch_trace,operations=Counter(x['operation'] for x in w.fabric.trace),aux=w.faustats))
# Independent CPU oracle on the same expert identities, pinning the endpoint order.
import torch
import torch.nn.functional as F
torch.manual_seed(914)
x=torch.randn(2,2048).half().float()
ref=torch.zeros(2,2048);outputs={};router={}
for e in sorted(set(sum(seq,[]))):
    g,u,dn=[(torch.randn(m,n)*.01).half().float() for m,n in [(768,2048),(768,2048),(2048,768)]]
    for token in range(2):
        if e not in seq[token]:continue
        a=x[token];wt=(seq[token].index(e)+1)/36;router[token,e]=wt
        z=(F.silu(g@a)*(u@a)).half().float()
        ref[token]+=wt*(dn@z)
        layout=make_mapping(2048,768,4,'B')
        parts=[(F.silu(g[slice(*r.gate_rows)]@a)*(u[slice(*r.up_rows)]@a)).half().float() for r in layout]
        outputs[token,e]=torch.cat([dn[slice(*r.down_rows)]@torch.cat(parts) for r in layout])
restored=torch.zeros_like(ref);ordered=[]
for r in sorted(w.records,key=lambda x:x['end']):
    token,e=r['token_id'],r['expert_id'];wt=router[token,e]
    restored[token]+=wt*outputs.pop((token,e))
    ordered.append(dict(token=token,expert=e,position=seq[token].index(e),weight=wt,task=r['task_id']))
assert not outputs
torch.testing.assert_close(ref,restored,rtol=1e-4,atol=1e-5)
save('prefill_pim_multitoken_validation.json',dict(scope='SYNTHETIC, S0 slice 3, 2 tokens, 16 jobs, CPU arithmetic independently replayed',status='PASS',formal='BLOCKED',returned=ordered,
    max_abs=(ref-restored).abs().max().item(),weight_bytes=stats['internal_B'],macs=k['macs'],fifo_peak_B=k['allocated_peak_bytes'],fifo_limit_B=params['fifo'],weight_fifo_peak_B=k['weight_fifo_peak_bytes'],
    queue_full_cycles=k['queue_full_cycles'],fifo_full_cycles=k['fifo_full_cycles'],peak_waiting=depth,outer_limit=16,excess_rejected=True,original_task_deque='no intrinsic cap',Z_logical_B_per_task=1536,
    Z_configured_B_per_bank=w.cfg.buffer['z_bytes'],endpoint_output_B=8192,drained=True,numerical_scope='CPU Layout B vs dense FP16-rounded inputs and Z, FP32 accumulation, no real weights'))
