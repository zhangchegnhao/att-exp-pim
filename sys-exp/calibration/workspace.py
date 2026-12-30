from base3 import *
# Existing four buffers stay pinned. One extra scratch region with fixed offsets per
# blocking phase. No scheduling changes or cross-token migration.
life=[];peak=[];budgets=[];alloc=[];roll=[];banks=[];summaries=[]
regs=read(o/'stack_resource_registry.json')['banks']
normal=[b for b in regs if b['kind']=='Normal']
byuid={r['uid']:r for r in rows(o/'normal_bank_capacity_report.csv') if r['case']=='K6' and r['scenario']=='reference'}
assert len(byuid)==3072
old=sum(int(r['allocated_B']) for r in rows(o/'runtime_workspace_budget.csv'))
assert old==311050240
existing=sum(int(r['allocated_B']) for r in byuid.values());assert existing==46882521088
available=sum(int(r['free_B']) for r in byuid.values());assert available==4606754816
high=Counter()
for f in ['runtime_workspace_budget','normal_weight_mapping']:
    for r in rows(o/(f+'.csv')):high[r['bank_uid']]=max(high[r['bank_uid']],int(r['stop'])%bank)
for b in normal:assert high[b['bank_uid']]==int(byuid[b['bank_uid']]['allocated_B'])
def allocate(label,need,record):
    remaining=need;offset=0;md=0;agg=defaultdict(Counter)
    for b in normal:
        uid=b['bank_uid'];r=byuid[uid]
        free=int(r['free_B']);used=int(r['allocated_B']);tail=int(r['metadata_B'])
        n=min(free,remaining);assert n%page==0 and used+n<=int(r['usable_B'])
        if n:
            assert tail+32<=page
            if record:alloc.append(dict(case=label,uid=uid,scratch_offset_B=offset,start=b['base']+used,stop=b['base']+used+n,bytes=n,metadata_address=b['base']+int(r['usable_B'])+tail,metadata_B=32))
            md+=32
        remaining-=n;offset+=n
        if record:
            vals=dict(existing_B=used,extra_B=n,free_B=free-n,usable_B=int(r['usable_B']),directory_in_tail_B=tail+32*int(n>0))
            banks.append(dict(case=label,uid=uid,**vals))
            for name in [f"S{b['stack_id']}",f"S{b['stack_id']}.D{b['die_id']}"]:agg[name].update(vals)
    if record:
        assert len(agg)==30 and sum(r['extra_B'] for k,r in agg.items() if '.' not in k)==offset
        for name,r in agg.items():
            assert r['free_B']==r['usable_B']-r['existing_B']-r['extra_B']>=0
            roll.append(dict(case=label,uid=name,**r))
    return dict(case=label,additional_B=need,placed_B=offset,metadata_in_tail_B=md,free_B=available-offset,shortfall_B=remaining,capacity_status='REJECTED' if remaining else 'FIT_CONDITIONAL')
for case in cases:
    for phase in ['Prefill','Decode']:
        b=case['batch'];n=case['prompt'] if phase=='Prefill' else 1;m=b*n
        label=case['case']+'_'+phase
        # Disjoint intervals [begin,end). Pinned contents still own space outside their live window.
        tensors=[]
        def add(key,size,left,right,pool='scratch'):
            tensors.append(dict(case=label,tensor=key,logical_B=size,page_B=align(size),begin=left,end_exclusive=right,pool=pool))
        add('hidden_pair',m*2048*4,0,9,'pinned')
        add('QKV',m*5120*2,1,4,'pinned')
        add('router_logits',m*128*2,4,6,'pinned')
        add('last_logits',b*151936*4,9,10,'pinned')
        add('norm',m*2048*2,0,2)
        add('QK_norm_RoPE',m*4608*2*2,1,3)
        add('attention_out',m*4096*2,2,4)
        if n==1:add('ATT_return_FP32',m*4096*4,2,3)
        add('router_softmax',m*128*4,4,6)
        add('weights_FP32_and_ID64',m*8*12,4,9)
        add('permutation_pair',m*8*16,5,9)
        add('expert_dispatch_top8',m*8*2048*2,5,7)
        add('gate_up_silu_Z_hot_envelope',m*8*768*2*4,6,7)
        add('expert_result_FP32_envelope',m*8*2048*4,6,8)
        add('scatter_FP32',m*8*2048*4,7,9)
        add('weighted_product_FP32',m*8*2048*4,8,9)
        add('combine_accum_FP32',m*2048*4,8,9)
        add('combine_cast',m*2048*2,8,9)
        add('send_staging',8*align(16384+32,32),2,8,'communication')
        add('receive_staging',8*align(16384+32,32),2,8,'communication')
        add('final_norm_last',b*2048*2,9,10)
        life.extend(tensors);scratchmax=live=0
        for step,name in enumerate(['norm','project','attention','O','route','dispatch','experts','scatter','combine','head']):
            group=[r for r in tensors if r['begin']<=step<r['end_exclusive']]
            scratch=sum(x['page_B'] for x in group if x['pool']!='pinned')
            logical=sum(x['logical_B'] for x in group)
            scratchmax=max(scratchmax,scratch);live=max(live,logical)
            peak.append(dict(case=label,step=step,stage=name,logical_live_B=logical,allocated_live_B=sum(x['page_B'] for x in group),communication_B=sum(x['page_B'] for x in group if x['pool']=='communication'),scratch_B=scratch,retained_plus_scratch_B=old+scratch))
        # First-fit only within fixed lifetimes. Peak sum alone does not establish continuity.
        assigned=[]
        for t in sorted((x for x in tensors if x['pool']!='pinned'),key=lambda x:(x['begin'],-x['page_B'])):
            pos=0
            for left,right,end in sorted(assigned):
                if end<=t['begin']:continue
                if pos+t['page_B']<=left:break
                pos=max(pos,right)
            t['offset_B']=pos;assigned.append((pos,pos+t['page_B'],t['end_exclusive']))
        for x,y in itertools.combinations([x for x in tensors if 'offset_B' in x],2):
            if max(x['begin'],y['begin'])<min(x['end_exclusive'],y['end_exclusive']):
                assert min(x['offset_B']+x['page_B'],y['offset_B']+y['page_B'])<=max(x['offset_B'],y['offset_B'])
        needed=max(r for _,r,_ in assigned)
        assert needed>=scratchmax
        rec=allocate(label,needed,True);summaries.append(rec)
        budgets.append(dict(**rec,peak_logical_B=live,pinned_B=old,peak_live_extra_B=scratchmax,fragmentation_B=needed-scratchmax,total_workspace_B=old+needed,allocator_reserved_B=None,kernel_library_workspace_B=None,grade='ARCHITECTURAL_ASSUMPTION'))
        if n>1:
            addsize=align(m*151936*2)
            summaries.append(allocate(label+'_full_logits',max(needed,addsize+align(m*2048*2)),False))
stress=next(x for x in summaries if x['case']=='K6_Prefill_full_logits')
assert stress['shortfall_B']>0
out('tensor_lifetime_inventory.csv',life);out('runtime_memory_peak_report.csv',peak)
out('updated_runtime_workspace_budget.csv',budgets);out('scratch_segments.csv',alloc)
out('updated_normal_banks.csv',banks);out('updated_normal_rollup.csv',roll)
save('updated_capacity_validation.json',dict(scope='conditional scratch reservation, no remap, no real allocator or library measurement',original_B=existing,original_free_B=available,original_workspace_B=old,banks_per_case=3072,dies=24,stacks=6,physical_peak='BLOCKED',cases=summaries,all_base_fit=all(x['shortfall_B']==0 for x in budgets),full_logits_negative=stress,unplaced_location='after final Normal bank '+normal[-1]['bank_uid'],ATT_EXP='unchanged',normal_limits_identical=all(x['bank_limits_B'][0]==16760832 for x in conf['scenarios'].values())))
