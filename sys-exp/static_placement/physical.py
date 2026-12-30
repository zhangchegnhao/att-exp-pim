from common2 import *
def map_all():
    resources=[]
    for i,r in enumerate(registry):
        origin=template[i%1024]
        assert all(int(origin[k])==r[k] for k in ('die_id','channel_id','pseudo_channel_id','rank_id','bank_group_id','bank_id'))
        bind={k:f"S{i//1024}"+origin[k][2:] if origin[k]!='N/A' else 'N/A' for k in ('controller_id','command_bus_id','data_bus_id','tsv_group_id','local_pim_port_id')}
        resources.append(dict(**r,**bind,base=i*bank,limit_offset={n:caps[n][r['kind']]['usable_per_bank_B'] for n in scenarios}))
        for n in scenarios:
            end=i*bank+resources[-1]['limit_offset'][n]
            validate(end-32,32,r['kind'],n)
            assert reject(validate,end,32,r['kind'],n) and reject(validate,end-32,64,r['kind'],n)
            assert encode(decode(end-1))==end-1
        assert route(i*bank,i//1024,r['kind'])['controller']==bind['controller_id']
        assert route(i*bank,(1+i//1024)%6,r['kind'])['timing']=='BLOCKED_UNCALIBRATED'
    for k,count in zip(('controller_id','command_bus_id','data_bus_id','tsv_group_id'),[96,96,192,192]):
        assert len(set(x[k] for x in resources))==count
    assert reject(decode,-1) and reject(decode,6*stack) and reject(validate,1,32,'Normal') and reject(validate,0,32,'ATT')
    save('stack_resource_registry.json',dict(scope='independent stack namespaces, per-channel CA, per-PC shared DQ/TSV, no fabric timing',banks=resources))
    save('multi_stack_address_space.json',dict(unit='byte',interval='[start,stop)',stacks=6,stride=stack,bits_high_to_low=dict(stack=3,channel=4,pseudo_channel=1,rank=1,bank_group=2,bank=2,row=14,column=5,byte=5),holes='stack >= 6 or bank_offset >= limit, tail metadata reserved separately',die='1A channel_die_mapping.csv lookup',slice='4*channel+2*PC+rank',cases='ALL plus exactly one K case',binding='common2.route',fabric='BLOCKED_UNCALIBRATED'))
    segments=[];logical=defaultdict(list);last={};samples=defaultdict(dict)
    for file in ('normal_weight_mapping','runtime_workspace_budget','expert_weight_fragment_mapping','kv_cache_placement'):
        for x in rows(o/(file+'.csv')):
            a,b=int(x['start']),int(x['stop']);r=validate(a,b-a,x['kind'])
            assert all(str(v)==x[k] for k,v in r.items()) and a%page==b%page==0
            assert encode(r)==a and encode(decode(b-1))==b-1
            for n in scenarios:validate(a,b-a,x['kind'],n)
            case=x.get('case','ALL');role=x.get('role','COLD' if x['kind']=='EXP' else 'KV')
            payload=int(x.get('payload_B') or x.get('size_B') or x['logical_kv_bytes'])
            if role!='KV':
                name=x['tensor_id'];off=int(x['tensor_offset_B']);logical[name].append((off,payload))
            else:name=x['kv_context_id']+'.H'+x['kv_head']+'.block'+x['block_first'];off=''
            segments.append(dict(case=case,object_id=name,layer_id=x['layer_id'],expert_id=x.get('expert_id',''),role=role,tensor_offset_B=off,start=a,stop=b,payload_B=payload,allocated_B=b-a,padding_B=b-a-payload,**r))
            if case in ('ALL','K6'):samples[r['stack_id']].setdefault(x['kind'],a)
    expected={x['tensor_id']:int(x['weight_bytes']) for x in rows(o/'full_model_tensor_inventory.csv')}
    expected.update({'workspace.'+k:v for k,v in zip(['hidden_pair','QKV','router_logits','last_logits'],[134217728,167772160,4194304,4861952])})
    assert set(logical)==set(expected)
    for name,parts in logical.items():
        pos=0
        for start,n in sorted(parts):assert pos==start;pos+=n
        assert pos==expected[name],(name,pos,expected[name])
    segments.sort(key=lambda x:(x['case'],x['start']))
    for x in segments:
        key=x['case'],x['bank_uid']
        assert x['start']>=last.get(key,0) and (x['case']=='ALL')==(x['kind']!='ATT')
        last[key]=x['stop']
    assert len(samples)==6 and all(len(v)==3 for v in samples.values())
    csvout('physical_address_mapping.csv',segments)
    save('probe_inputs.json',samples)
    save('address_alias_validation.json',dict(status='PASS',unique_banks=len(resources),segments=len(segments),objects=len(expected),invalid_boundaries_rejected=2*3*6144,local_bindings=6144,remote_blocks=6144,interval_overlap=0,exact_weight_coverage=True,case_reuse='KV mutually exclusive'))
    return segments
if __name__=='__main__':map_all()
