from common2 import *
from expert_die_sim.placement import Residency,topology,assign
from expert_die_sim.workload import statistics,routes
from expert_sim.mapping import make_mapping
from expert_sim.computing_group import shape
tensors=rows(o/'full_model_tensor_inventory.csv')
labels=rows(o/'hot_cold_classification.csv')
lookup={(int(r['layer_id']),int(r['expert_id'])):r for r in labels}
pars=base.copy();params=read(z/'exp_die_resource_model.json')['params']
assert shape(params,4)==(786432,786432)
def place_cold(syn=False):
    selected=defaultdict(list);output=[];frags=[];groups=[];dirs=[]
    if not syn:
        for x in lines(root/'pilot_8x8/router.jsonl'):selected[x['layer']].append(x['expert_ids'])
    for l in range(48):
        if syn:
            selected[l]=routes('W2',1024,8,1042+l,128)
            counts=Counter(itertools.chain.from_iterable(selected[l]))
            cold=sorted(sorted(range(128),key=lambda e:(-counts[e],e))[96:])
        else:cold=[e for e in range(128) if lookup[l,e]['classification']=='COLD']
        assert len(cold)==32
        for g in range(2):
            members=cold[16*g:16*g+16];index={e:i for i,e in enumerate(members)}
            ids=[[index[e] for e in seq if e in index] for seq in selected[l]]
            freq,pair=statistics(ids,16)
            start=slices['EXP'][2*l+g]*16
            reg=registry[start];slice_base=start*bank
            cap=caps['reference']['EXP']['usable_per_bank_B']//slotsize
            assert cap==6 and all(v['EXP']['usable_per_bank_B']//slotsize==cap for v in caps.values())
            placement=assign('E3',4,cap,freq,pair)
            assert assign('E3',4,cap,freq,pair)==placement
            loc=Residency(params,topology(16,4),[((l,e),i) for e,i in zip(members,placement)])
            assert max(loc.used.values())<=cap*slotsize
            for i in range(4):
                b=start+i*4
                groups.append(dict(layer_id=l,group_id=g,stack_id=reg['stack_id'],die_id=reg['die_id'],slice_id=reg['slice_id'],ecg_id=i,ecg_uid=registry[b]['bank_uid'].rsplit('.',1)[0],bank_start=b,expert_ids=[e for e,t in zip(members,placement) if t==i],slots=placement.count(i),limit=cap,profile_choices=int(sum(freq[k] for k,x in enumerate(placement) if x==i)),profile='SYNTHETIC' if syn else 'REAL_DECODE_GATE_PILOT'))
            for q,e in enumerate(members):
                row=loc.rows[l,e];ecg=row['ecg_id'];slot=row['slot'];b=start+4*ecg
                if not syn:assert freq[q]==int(lookup[l,e]['activation_count'])
                fields=dict(layer_id=l,expert_id=e,stack_id=reg['stack_id'],die_id=reg['die_id'],slice_id=reg['slice_id'],ecg_id=ecg,ecg_uid=registry[b]['bank_uid'].rsplit('.',1)[0],slot=slot)
                addrs={};uids=[registry[start+r]['bank_uid'] for r in row['physical_bank_ids']]
                for op in ['gate','up','down']:
                    key=op+'_weight_addresses'
                    addrs[key]=[slice_base+x for x in row[key]]
                    for k,(a,m) in enumerate(zip(addrs[key],make_mapping(2048,768,4,'B'))):
                        r=validate(a,786432,'EXP')
                        assert r['bank_uid']==uids[k] and r['bank_id']==k and r['bank_group_id']==ecg
                        begin,end=getattr(m,op+'_rows');stride=768 if op=='down' else 2048
                        assert (end-begin)*stride*2==786432
                        frags.append(dict(tensor_id=tid(l,e,op),layer_id=l,expert_id=e,matrix=op,fragment_id=k,ecg_uid=fields['ecg_uid'],slot=slot,row_begin=begin,row_end=end,tensor_offset_B=begin*stride*2,start=a,stop=a+786432,size_B=786432,**r))
                output.append(dict(**fields,bank_ids=uids,**addrs,weight_bytes=9437184,metadata_bytes=112,profile_frequency=int(freq[q])/(len(ids)*8),profile='SYNTHETIC' if syn else 'REAL_DECODE_GATE_PILOT',placement_status='VALIDATED'))
                dirs.append(dict(**fields,metadata_bank=registry[b]['bank_uid'],metadata_B=112,**{n+'_address':b*bank+caps[n]['EXP']['usable_per_bank_B']+112*slot for n in scenarios},**addrs))
    assert len(output)==1536 and len(frags)==18432 and len(set(x['start'] for x in frags))==len(frags)
    assert all(len(x['expert_ids'])==x['slots']<=6 for x in groups)
    bybank=defaultdict(list)
    for f in frags:bybank[f['bank_uid']].append((f['start'],f['stop']))
    for spans in bybank.values():
        prev=0
        for a,b in sorted(spans):assert a>=prev and a%1024==0;prev=b
    if syn:
        csvout('synthetic_ecg_control.csv',groups)
        csvout('synthetic_placement_control.csv',output)
        csvout('synthetic_expert_weight_fragment_mapping.csv',frags)
        csvout('synthetic_expert_directory.csv',dirs)
        assert sum(x['profile_choices'] for x in groups)>0
        return
    csvout('cold_expert_placement.csv',output);csvout('expert_ecg_mapping.csv',groups)
    csvout('expert_weight_fragment_mapping.csv',frags);csvout('expert_directory.csv',dirs)
    # Seventh G4 footprint, and a seventh assignment via the original bounded E3 entry point.
    assert reject(validate,frags[0]['start']//bank*bank+6*slotsize,slotsize,'EXP')
    f,c=statistics([list(range(8))],25)
    failed=reject(assign,'E3',4,6,f,c)
    save('exp_placement_validation.json',dict(status='PASS',source_sha=sha('expert_die_sim/placement.py'),ecgs=len(groups),slices=96,workers=len(bybank),experts=len(output),slots=384*6,occupancy=Counter(x['slots'] for x in groups),bytes=sum(x['size_B'] for x in frags),metadata_B=112*len(output),seventh_slot_rejected=True,slice_overflow_rejected=failed,profile_selections=sum(x['profile_choices'] for x in groups)))
def normal(prefix=""):
    def table(file,data):csvout(prefix+file,data)
    # Give each stack fixed hot identities. Distribute pages of other tensors across stacks, then fill banks in order.
    normal_ids=bankids['Normal'];assert len(normal_ids)==3072
    blocks=defaultdict(list);hot=[];chunks=[];work=[]
    tensor_lookup={x['tensor_id']:x for x in tensors}
    for l in range(48):
        members=[e for e in range(128) if lookup[l,e]['classification']=='HOT']
        assert len(members)==96
        for i,e in enumerate(members):
            for op in ('gate','up','down'):
                t=tid(l,e,op);blocks[i%6].append((t,l,e,0,int(tensor_lookup[t]['weight_bytes']),'HOT'))
    def divide(name,l,size,role):
        units=align(size,page)//page;offset=0
        for st in range(6):
            n=min(size-offset,(units//6+int(st<units%6))*page)
            if n:blocks[st].append((name,l,-1,offset,n,role))
            offset+=n
        assert offset==size
    for t in tensors:
        if int(t['expert_id'])<0:divide(t['tensor_id'],int(t['layer_id']),int(t['weight_bytes']),'NON_EXPERT')
    pool=[('hidden_pair',8*2048*4*2048),('QKV',8*2048*(2*4096+4*512)),('router_logits',8*2048*2*128),('last_logits',8*151936*4)]
    assert sum(align(v,page) for _,v in pool)==311050240
    for name,n in pool:divide('workspace.'+name,-1,n,'WORKSPACE')
    byexpert=defaultdict(list)
    for st,blocks0 in blocks.items():
        total=sum(align(n,page) for _,_,_,_,n,_ in blocks0)
        quota=align(math.ceil(total/512),page)
        assert quota<=caps['reference']['Normal']['usable_per_bank_B']
        used=0
        for t,l,e,offset,size,role in blocks0:
            while size:
                b,off=divmod(used,quota);assert b<512
                b=normal_ids[st*512+b];a=b*bank+off
                payload=min(size,quota-off);padded=align(payload,page)
                r=validate(a,padded,'Normal')
                assert r['stack_id']==st and a%page==0
                seg=dict(tensor_id=t,layer_id=l,expert_id=e,role=role,tensor_offset_B=offset,start=a,stop=a+padded,payload_B=payload,allocated_B=padded,padding_B=padded-payload,**r)
                if role=='WORKSPACE':work.append(seg)
                else:chunks.append(seg)
                if e>=0:byexpert[l,e].append(seg)
                used+=padded;size-=payload;offset+=payload
        assert used==total
    metadata=Counter()
    for x in chunks+work:
        b=x['start']//bank
        x['metadata_B']=32;x['metadata_address']=b*bank+caps['reference']['Normal']['usable_per_bank_B']+metadata[b]
        metadata[b]+=32
        assert metadata[b]<=page
    for (l,e),segs in sorted(byexpert.items()):
        stacks={r['stack_id'] for r in segs};assert len(stacks)==1
        addresses=[[x['start'],x['payload_B'],x['tensor_offset_B'],x['tensor_id']] for x in segs]
        hot.append(dict(layer_id=l,expert_id=e,stack_id=stacks.pop(),die_ids=sorted({x['die_id'] for x in segs}),slice_ids=sorted({x['slice_id'] for x in segs}),expert_weight_addresses=addresses,
           metadata_bytes=len(segs)*32,weight_bytes=sum(x['payload_B'] for x in segs),target_device='GPU',path='Normal → GPU, uncalibrated',placement_status='VALIDATED'))
    assert len(hot)==4608 and all(x['weight_bytes']==9437184 for x in hot)
    table('normal_weight_mapping.csv',chunks);table('runtime_workspace_budget.csv',work);table('hot_expert_placement.csv',hot)
    used=Counter()
    for r in chunks+work:used[r['role']]+=r['payload_B']
    assert used==dict(HOT=4608*9437184,NON_EXPERT=3082186752,WORKSPACE=sum(v for _,v in pool))
    assert all(x['stop']<=y['start'] for x,y in itertools.pairwise(sorted(chunks+work,key=lambda x:x['start'])))
    pad=sum(x['padding_B'] for x in chunks+work)
    save(prefix+'normal_placement_validation.json',dict(status='PASS',payload=used,padding_B=pad,capacity_B=len(normal_ids)*caps['reference']['Normal']['usable_per_bank_B'],remaining_B=len(normal_ids)*caps['reference']['Normal']['usable_per_bank_B']-sum(used.values())-pad,metadata_in_tail_B=sum(metadata.values()),hot_experts=len(hot),segments=len(chunks),workspace_segments=len(work)))
if __name__=='__main__':place_cold();place_cold(True);normal()

