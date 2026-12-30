from common2 import *
from att_dram.integrated.final import InitializeAttDRAM,AttDRAMWorkload
from io_utils import A
def plan(n,name='reference'):
    a=InitializeAttDRAM(AttDRAMWorkload(32,4,n),A,{'capacity':caps[name]['ATT']['usable_per_bank_B']},fast=True)
    ext=a.AllocateKVCache().extents
    assert a.strategy=='Extended-M6' and a.h['controller_budget_B']==131072
    assert a.descriptors==408+64*math.ceil(n/32)
    groups=defaultdict(list)
    for req,h,k,b,x in ext:
        assert req==0 and x%page==0
        groups[b].append((h,k,x))
    assert len(groups)==8 and len(ext)==len({(h,k) for _,h,k,b,x in ext})==4*math.ceil(n/32)
    return groups,a.descriptors
def budget(amount,limit):
    if amount>limit:raise ValueError('capacity exceeded')
def test():
    assert len(bankids['ATT'])==1536 and len({(registry[i]['stack_id'],registry[i]['die_id']) for i in bankids['ATT']})==12
    summaries=[];contexts=[];placement=[];desc=[]
    ref=rows(z/'kv_capacity_limit.csv')
    for idx,(batch,n) in enumerate(itertools.product([1,4,8],[512,2048]),1):
        case=f'K{idx}';t=n+15;groups,md=plan(t);by=Counter();pages=0
        for rid,l in itertools.product(range(batch),range(48)):
            seq=rid*48+l;slot,si=divmod(seq,96);sl=slices['ATT'][si];r=registry[sl*16]
            name=f'{case}.R{rid}.L{l}';ranges=[];banks=[]
            info=dict(case=case,request_id=rid,layer_id=l,kv_context_id=name)
            by[sl]+=md
            for b,ls in sorted(groups.items()):
                h,k,_=ls[0]
                assert ls==[(h,k+2*i,page*i) for i in range(len(ls))]
                alloc=len(ls)*page;start=(sl*16+b)*bank+slot*alloc
                payload=sum(512*min(32,t-32*block) for _,block,_ in ls)
                a=validate(start,alloc,'ATT')
                assert a['slice_id']==sl%64
                placement.append(dict(**info,kv_head=h,block_first=k,block_stride=2,block_count=len(ls),page_B=page,start=start,stop=start+alloc,logical_kv_bytes=payload,allocated_kv_bytes=alloc,**a))
                banks.append(a['bank_uid']);ranges.append([start,start+alloc])
            total=sum(b-a for a,b in ranges);pages+=total
            assert sum(x['logical_kv_bytes'] for x in placement[-8:])==t*2048
            contexts.append(dict(**info,stack_id=r['stack_id'],die_id=r['die_id'],slice_id=r['slice_id'],bank_ids=banks,kv_address_ranges=ranges,positions=t,logical_kv_bytes=t*2048,allocated_kv_bytes=total,descriptor_bytes=md,descriptor_offset=slot*md,active_bank_count=len(banks)))
        for sl in slices['ATT']:
            budget(by[sl],131072)
            desc.append(dict(case=case,stack_id=sl//64,slice_id=sl%64,contexts=by[sl]//md,descriptor_B=by[sl],limit_B=131072,free_B=131072-by[sl]))
        assert len(set(x['kv_context_id'] for x in contexts if x['case']==case))==batch*48
        prev=next(x for x in ref if x['scenario']=='reference' and (x['stacks'],x['batch'],x['prompt'])==('6',str(batch),str(n)))
        assert [pages,sum(by.values()),batch*48*t*2048]==[int(prev[k]) for k in ['allocated_B','descriptor_B','logical_B']]
        summaries.append(dict(case=case,batch=batch,prompt=n,output=16,positions=t,contexts=batch*48,logical_B=batch*48*t*2048,allocated_B=pages,descriptor_B=sum(by.values()),peak_descriptor_B=max(by.values()),status='PASS'))
    boundary=[]
    for name in scenarios:
        limit=caps[name]['ATT']['usable_per_bank_B']
        for batch in (1,4,8):
            peak=max(1,batch//2)
            cap=int(next(x['max_tokens_per_sequence'] for x in ref if x['scenario']==name and x['stacks']=='6' and int(x['batch'])==batch))
            for t in (cap,cap+1):
                g,m=plan(t,name);used=max(map(len,g.values()))*page*peak
                if t==cap:budget(used,limit);budget(m*peak,131072)
                elif t>model['max_position_embeddings']:assert reject(budget,t,model['max_position_embeddings'])
                else:assert reject(budget,used,limit) if used>limit else reject(budget,m*peak,131072)
                boundary.append(dict(scenario=name,batch=batch,T=t,peak_B=used,limit_B=limit,descriptor_B=m*peak,reason='fits' if t==cap else 'model' if t>model['max_position_embeddings'] else 'bank' if used>limit else 'descriptor',accepted=t==cap))
    assert next(x['T'] for x in boundary if x['batch']==8 and x['scenario']=='reference')==14528
    budget(131072,131072);assert reject(budget,131073,131072)
    csvout('kv_cache_placement.csv',placement);csvout('kv_context_mapping.csv',contexts);csvout('kv_descriptor_budget.csv',desc)
    save('kv_capacity_validation.json',dict(status='PASS',cases=summaries,boundary=boundary,descriptor_overflow_rejected=True,descriptor_unit='slice SRAM',contexts=len(contexts)))
    api=get('att_api_lifecycle.json')
    assert len(api)==30 and all(x['VTB_bypass_B']>0 and x['writes']>0 and x['drained']==(x['step']==15) and x['descriptor_B']==plan(x['positions'])[1] for x in api)
    save('kv_lifecycle_validation.json',dict(status='PASS',scope='single-context API and static reservation, drain before context switch',appends=len(api),closures=sum(x['phase']=='closed' for x in api),peak_matches_append=True,VTB_bypass_B=sum(x['VTB_bypass_B'] for x in api),multi_context_execution='NOT_VALIDATED',persistence='regression/limited_persistence.json and stack_probes.json (version checks only)'))
if __name__=='__main__':test()
