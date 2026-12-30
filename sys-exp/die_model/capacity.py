from base import *
from att_port import InitializeAttDRAM,AttDRAMWorkload,A
from resources import fixture
from expert_die_sim.placement import Residency,topology
from functools import lru_cache
from itertools import product
m=model
h,q,k,d,v,l,e,z=[m[x] for x in 'hidden_size num_attention_heads num_key_value_heads head_dim vocab_size num_hidden_layers num_experts moe_intermediate_size'.split()]
assert (h,q,k,d,v,l,e,z,m['num_shared_experts'],m['experts_per_token'])==(2048,32,4,128,151936,48,128,768,0,8)
inv=[]
for name,count,items in [('embedding',1,v*h),('lm_head',1,v*h),('final_norm',1,h),('Q',l,h*q*d),('K',l,h*k*d),('V',l,h*k*d),('O',l,h*q*d),('router',l,e*h),('input_norm',l,h),('post_norm',l,h),('Q_norm',l,d),('K_norm',l,d)]+[(n,l*e,h*z) for n in ['Gate','Up','Down']]:
    inv.append(dict(component=name,count=count,elements_each=items,total_B=2*count*items,precision='BF16 official, FP16 simulation',target='Normal' if count<l*e else 'Normal or EXP',source='configs/qwen3_30b_a3b.yaml + official index'))
out('model_capacity_inventory.csv',inv)
weights=sum(r['total_B'] for r in inv)
unit=6*h*z
shard=unit//4
non=weights-l*e*unit
assert weights==61064245248 and non==3082186752 and unit==9437184
assert 4*l*k*d*8*2063==1622409216
# Constructive reservation: page-striped Normal; no replicas, no overlap. Raw metadata occupies a separate reserved tail.
ceil=math.ceil
class Allocator:
    def __init__(self,limit):self.limit=limit;self.end=0
    def allocate(self,n,granule):
        if n<=0 or n%granule or self.end+n>self.limit:raise ValueError('CAPACITY_INFEASIBLE')
        self.end+=n
        return self.end-n
neg=0
for name,ds in load(o/'die_capacity_model.json').items():
    for die,r in ds.items():
        a=Allocator(r['usable_per_bank_B']);a.allocate(a.limit,page)
        for n in (page,1,-page):
            try:a.allocate(n,page)
            except ValueError:neg+=1
            else:raise AssertionError
assert neg==27
@lru_cache(None)
def plan(t):
    a=InitializeAttDRAM(AttDRAMWorkload(q,k,t),A);mplan=a.AllocateKVCache()
    assert a.strategy=='Extended-M6'
    used=Counter(b for _,_,_,b,_ in mplan.extents)
    assert len(used)==8 and max(used.values())==ceil(t/64) and sum(used.values())==4*ceil(t/32)
    assert len({(b,off) for *_,b,off in mplan.extents})==len(mplan.extents)
    assert all(off%page==0 and off+page<=used[b]*page for *_,b,off in mplan.extents)
    assert a.descriptors==408+64*ceil(t/32)
    return max(used.values())*page,a.descriptors
def max_tokens(per,limit):
    def ok(t):return per*ceil(t/64)*page<=limit and per*(408+64*ceil(t/32))<=131072
    lo,hi=0,m['max_position_embeddings']+1
    while hi>lo+1:
        mid=(lo+hi)//2
        if ok(mid):lo=mid
        else:hi=mid
    if lo:
        b,md=plan(lo)
        assert per*b<=limit and per*md<=131072
    assert lo==40960 or not ok(lo+1)
    return lo
stack=[];systems=[];cold=[];kv=[];checks=[]
a0=load(o/'die_capacity_model.json')
config=load(u/'baseline.yaml')['F']
p0,t0=fixture()
for name,ds in a0.items():
    nl,al,el=[ds[r]['usable_per_bank_B'] for r in atypes]
    per_group=el//shard
    assert 0<per_group and per_group*shard<=el<(per_group+1)*shard
    assert max(t0.used.values())<=el
    # Supply an anonymous occupancy test, no actual frequency mapping or hot/cold selection.
    test=Residency(p0,topology(16,4),[((0,i),i//per_group) for i in range(4*per_group)])
    assert max(test.used.values())<=el
    for b,used in test.used.items():
        allocate=Allocator(el)
        for _ in range(per_group):allocate.allocate(shard,row)
        try:allocate.allocate(shard,row)
        except ValueError:pass
        else:raise AssertionError
    checks.append(dict(scenario=name,slots_per_ecg=per_group,original_E3_max_used_B=max(t0.used.values()),per_bank_limit=el,
        verified_anonymous_slots=len(test.rows),next_slot_rejected=True,slot_rows=shard//row))
    budget={d:n*ds[d]['usable_B'] for d,n in zip(atypes,[4,2,2])}
    stack.append(dict(scenario=name,ratio='4:2:2',raw_B=8*raw,effective_B=sum(n*ds[d]['effective_B'] for d,n in zip(atypes,[4,2,2])),
          **{k+'_B':v for k,v in budget.items()},usable_B=sum(budget.values()),tail_reserve_B=1024*page,EXP_slots=64*per_group,EXP_payload_B=64*per_group*unit))
    for N in range(1,10):
        norm,atm,exm=[budget[d]*N for d in atypes]
        coldmax=min(l*e,N*64*per_group)
        # Directory with a 64-bit pointer per matrix per member, 2x32-bit ids and ECG/slot = 4 words in total.
        directory=112*coldmax
        assert 112*per_group<=page
        for batch,prompt in product(config['batch_sizes'],config['input_lengths']):
            length=prompt+config['output_length']-1;contexts=batch*l
            slices=N*16
            per=ceil(contexts/slices);local,descriptor=plan(length)
            kvB=4*l*k*d*batch*length
            kvpad=contexts*4*ceil(length/32)*page
            desc=descriptor*contexts
            bound=max_tokens(per,al)
            fit=per*local<=al and per*descriptor<=131072 and kvpad<=atm and length<=bound
            kv.append(dict(scenario=name,stacks=N,batch=batch,prompt=prompt,peak_length=length,logical_B=kvB,allocated_B=kvpad,
                descriptor_B=desc,contexts_per_busiest_slice=per,peak_B_per_active_bank=per*local,peak_descriptor_B=per*descriptor,
                available_B=atm,max_tokens_per_sequence=bound,max_logical_KV_B=bound*4*l*k*d*batch,fit=fit))
            if (batch,prompt)!=(8,2048):continue
            # Explicit limited runtime pool for two FP16 hidden states and logits, both full-prompt and last-token diagnostics.
            for policy,tokens in [('decode_buffer',batch),('prompt_workspace',batch*prompt)]:
                runtime=ceil((tokens*(4*h+2*q*d+4*k*d+2*e)+batch*v*4)/page)*page
                need=ceil(non/page)*page+runtime
                minimum=max(0,ceil((need+unit*l*e-norm)/unit))
                enough=minimum<=coldmax and fit
                # Even striping over Normal physical banks; each 9 MiB tensor triplet is a multiple of 16 KiB.
                nmax=ceil((need+(l*e-coldmax)*unit)/(page*N*512))*page
                if enough:
                    assert nmax<=nl and need+(l*e-minimum)*unit<=norm
                    assert not minimum or need+(l*e-minimum+1)*unit>norm
                    assert 112*coldmax<=N*2*128*page
                rec=dict(scenario=name,stacks=N,workspace=policy,cold_min=minimum,cold_max=coldmax,
                    cold_min_B=minimum*unit,cold_max_B=coldmax*unit,interval='[%d,%d]'%(minimum,coldmax) if enough else 'EMPTY',fit=enough)
                cold.append(rec)
                systems.append(dict(**rec,normal_available_B=norm,nonexpert_B=non,runtime_B=runtime,normal_at_max_cold_B=need+(l*e-coldmax)*unit,
                    normal_peak_bank_at_max_cold_B=nmax,normal_slack_B=norm-need-(l*e-coldmax)*unit,
                    expert_available_B=exm,expert_metadata_reserved_tail_use_B=directory,ECG_limit=per_group,KV_B=kvpad,descriptor_B=desc,KV_fit=fit,
                    sum_available_B=norm+atm+exm,limitation='Normal weights vs ECG slots' if not minimum<=coldmax else 'KV' if not fit else 'conditional capacity only'))
out('stack_capacity_budget.csv',stack);out('system_capacity_feasibility.csv',systems);out('cold_expert_capacity_interval.csv',cold);out('kv_capacity_limit.csv',kv)
save('allocation_checks.json',dict(negative=neg,layouts=checks,official_weight_index_total_B=weights,max_KV_B=max(x['logical_B'] for x in kv),per_slot_B=unit,
    actual_ATT_lengths=plan.cache_info().currsize,att_formula='4 * ceil(t/32) pages; max per bank ceil(t/64); metadata 408 + 64 * ceil(t/32)',valid='context pinning, no replication'))
print(*[x for x in cold if x['scenario']=='reference' and x['stacks'] in (5,6)],sep='\n')

# Materialize an anonymous witness for both six-stack endpoints. No expert identity assignment.
witness=[]
for r in systems:
    if r['stacks']!=6 or r['workspace']!='prompt_workspace':continue
    n=r['stacks'];name=r['scenario']
    ds=a0[name]
    for cold_count in [r['cold_min'],r['cold_max']]:
        work=dict(Normal=(ceil(non/page)*page+r['runtime_B']+(l*e-cold_count)*unit)//page,ATT=384,EXP=cold_count)
        peak=Counter();total=Counter();dirs=Counter()
        for i in range(n):
            for ix,x in enumerate(banks):
                dev=atypes[['NORMAL_DRAM','ATT_DRAM','EXP_DRAM'].index(x['die_type'])]
                limit=ds[dev]['usable_per_bank_B']
                if dev=='Normal':
                    by=divmod(work[dev],n*512)
                    count=by[0]+int(total['normal_index']<by[1]);total['normal_index']+=1
                    size=count*page
                elif dev=='EXP':
                    by=divmod(cold_count,n*64)
                    count=by[0]+int(total['ecg_index']<by[1]);size=shard*count
                    if ix%4==3:total['ecg_index']+=1
                    assert count*112<=page
                else:
                    count=4
                    active=ix%4<2
                    size=(33 if ix%4==0 else 32)*count*page if active else 0
                    assert count*plan(2063)[1]<=131072
                assert 0<=size<=limit
                if size:assert Allocator(limit).allocate(size,row)==0
                peak[dev]=max(peak[dev],size);total[dev]+=size
                witness.append(dict(scenario=name,cold_count=cold_count,stack=i,die=x['die_id'],bank=x['bank_uid'].replace('S0.',f'S{i}.'),kind=dev,begin=ix*bank,end=ix*bank+size,limit=ix*bank+limit,slack_B=limit-size))
        assert total['Normal']==work['Normal']*page and total['EXP']==cold_count*unit and total['ATT']==r['KV_B']
out('six_stack_bank_witness.csv',witness)

