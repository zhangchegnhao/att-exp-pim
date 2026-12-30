from common2 import *
import unicodedata
def audit():
    inputs=[u/'SYS-EXP-00_precheck_report.md',z.parents[1]/'SYS-EXP-00B-0/run01/SYS-EXP-00B-0_report.md',p/'SYS-EXP-00B-1A_report.md']
    inputs +=[z/f for f in '''SYS-EXP-00B-1B_report.md heterogeneous_hardware_baseline.yaml hbm3_reference_die.yaml normal_dram_resource_model.json att_die_resource_model.json exp_die_resource_model.json die_capacity_model.json effective_capacity_config.yaml usable_address_ranges.csv ecg_physical_mapping.csv model_capacity_inventory.csv system_capacity_feasibility.csv cold_expert_capacity_interval.csv six_stack_bank_witness.csv kv_capacity_limit.csv hardware_scenarios.yaml integration_readiness_updated.json missing_parameters_updated.csv'''.split()]
    inputs+=[Path('configs/qwen3_30b_a3b.yaml'),Path('expert_die_sim/placement.py'),Path('expert_sim/computing_group.py'),Path('att_dram/integrated/final.py'),Path.home()/'gpu_hbm_cxl/src/sieve_replay/capture/qwen3_router.py',p/'channel_die_mapping.csv']
    assert read(z/'integration_readiness_updated.json')['decision']=='CONDITIONAL_GO'
    assert len(rows(z/'six_stack_bank_witness.csv'))==36864
    assert all(read(z/f'{typ}_resource_model.json')['banks']==128 for typ in ['normal_dram','att_die','exp_die'])
    assert len(bankids['Normal'])==3072 and len(slices['ATT'])==len(slices['EXP'])==96
    assert len(rows(z/'ecg_physical_mapping.csv'))==64 and len({r['bank_uid'] for r in registry})==6144
    limits=read(z/'effective_capacity_config.yaml')
    for x in rows(z/'usable_address_ranges.csv'):
        t=decode(int(x['start']));name=x['scenario'];kind=x['kind']
        assert t['bank_uid']==x['bank'] and t['kind']==kind and int(x['stop_exclusive'])-int(x['start'])==caps[name][kind]['usable_per_bank_B']==limits['limit_B'][name][kinds.index(kind)]==base['scenarios'][name]['bank_limits_B'][kinds.index(kind)]
    assert model==base['model'] and base['architecture']=='B'
    save('hardware_baseline_manifest.json',dict(inputs={str(f):sha(f) for f in inputs},commercial_package=None,system='Architecture B',timing='single-stack only',approval_changed=False))
    save('static_placement_hardware_config.yaml',dict(**{**base,'stacks':6},primary='reference',sensitivity=['conservative','optimistic'],engine='SYS_EXP_EventEngine',backend='AttAcc_Modified_Ramulator2_HBM3_PIM + 1B Domain',stack_id_range=[0,5],address_stride_B=stack,storage_bytes_per_element=2,per_stack={'Normal':4,'ATT':2,'EXP':2},dynamic_offloading=False,dynamic_placement=False,heterogeneous_pipeline=False,active_slices_per_layer_EXP=2))
def tensors():
    l,h,q,k,d,e,zdim,v=[model[x] for x in 'num_hidden_layers hidden_size num_attention_heads num_key_value_heads head_dim num_experts moe_intermediate_size vocab_size'.split()]
    assert (l,h,q,k,d,e,zdim,v,model['experts_per_token'],model['num_shared_experts'])==(48,2048,32,4,128,128,768,151936,8,0)
    ts=[];es=[]
    def add(layer,expert,op,name,*shape):
        ts.append(dict(tensor_id=name,layer_id=layer,expert_id=expert,component=op,shape=list(shape),elements=math.prod(shape),weight_bytes=2*math.prod(shape),official='BF16',simulation='FP16',loaded=False))
    add(-1,-1,'embedding','model.embed_tokens.weight',v,h)
    add(-1,-1,'final_norm','model.norm.weight',h)
    add(-1,-1,'lm_head','lm_head.weight',v,h)
    for i in range(l):
        pre=f'model.layers.{i}.'
        for op,n,shape0 in [('Q','self_attn.q_proj',(q*d,h)),('K','self_attn.k_proj',(k*d,h)),('V','self_attn.v_proj',(k*d,h)),('O','self_attn.o_proj',(h,q*d)),('Q_norm','self_attn.q_norm',(d,)),('K_norm','self_attn.k_norm',(d,)),('router','mlp.gate',(e,h)),('input_norm','input_layernorm',(h,)),('post_norm','post_attention_layernorm',(h,))]:
            add(i,-1,op,pre+n+'.weight',*shape0)
        for b in range(e):
            for op in ['Gate','Up','Down']:add(i,b,op,tid(i,b,op),*((h,zdim) if op=='Down' else (zdim,h)))
            es.append(dict(layer_id=i,expert_id=b,expert_uid=f'L{i}.E{b}',tensors=[x['tensor_id'] for x in ts[-3:]],weight_bytes=sum(x['weight_bytes'] for x in ts[-3:])))
    assert len(ts)==len({x['tensor_id'] for x in ts})==18867 and len(es)==len({x['expert_uid'] for x in es})==6144
    sums=Counter()
    for x in ts:sums[x['component']]+=x['weight_bytes']
    assert sums=={x['component']:int(x['total_B']) for x in rows(z/'model_capacity_inventory.csv')}
    experts=sum(x['weight_bytes'] for x in es);total=sum(sums.values())
    assert set(x['weight_bytes'] for x in es)=={9437184} and (total,experts,total-experts)==(61064245248,57982058496,3082186752)
    csvout('full_model_tensor_inventory.csv',ts);csvout('full_model_expert_inventory.csv',es)
    save('model_parameter_validation.json',dict(status='PASS',tensors=len(ts),experts=len(es),single_B=es[0]['weight_bytes'],total_B=total,experts_B=experts,non_expert_B=total-experts,parameters=total//2,model=model,loaded=False,untied=True,source='1B verified shapes, no numerical equivalence claim'))
def manifest():
    # Predeclare entire source groups before looking at any selection counts.
    profile=['pilot_8x8']
    held=sorted(d.name for d in root.glob('kv_b*') if d.is_dir())
    assert len(held)==5
    members={};tokens={};clean={}
    baseline={r['trace']:r for r in rows(u/'router_trace_inventory.csv')}
    for name in profile+held:
        path=root/name;meta=read(path/'manifest.json')
        assert sha(path/'manifest.json')==baseline[name]['manifest_sha256']
        assert sha(path/'router.jsonl')==meta['trace_sha256'] and sha(path/'prompts.jsonl')==meta['prompts']['sha256']
        assert meta['model']['name']==model['name'] and meta['model']['revision']=='ad44e777bcd18fa416d9da3bd8f70d33ebb85d39'
        requests=[]
        for x in lines(path/'prompts.jsonl'):
            rid=x['request_id']
            t=' '.join(unicodedata.normalize('NFKC',x['prompt']).lower().split())
            assert rid not in clean;clean[rid]=t
            words=re.findall(r'\w+',t)
            tokens[rid]={tuple(words[i:i+5]) for i in range(len(words)-4)}
            requests.append(dict(request_id=rid,normalized_hash=digest(t),template_hash=digest(re.sub(r'\d+','#',t))))
        assert len(requests)==meta['workload']['batch_size']
        members[name]=dict(trace=name,path=str(path),manifest=meta,requests=requests)
    prof={r['request_id'] for n in profile for r in members[n]['requests']}
    ev={r['request_id'] for n in held for r in members[n]['requests']}
    pairs=list(itertools.product(sorted(prof),sorted(ev)))
    assert len(prof)==8 and len(ev)==56 and not prof&ev
    assert not any(clean[a] in clean[b] or clean[b] in clean[a] for a,b in pairs)
    t_overlap=sum(bool(tokens[a]&tokens[b]) for a,b in pairs)
    assert not t_overlap
    save('profiling_dataset_manifest.json',dict(role='REAL_DECODE_GATE_PILOT',sources=[members[n] for n in profile],selection='all project-pilot-prompts, all 8 steps',generalization='NOT_VALIDATED',dispatch='not recorded',prefill='MISSING'))
    save('evaluation_dataset_manifest.json',dict(role='HELD_OUT',sources=[members[n] for n in held],used_for_placement=False,used_for_evaluation=False,warning='long contexts share templates; keep together'))
    save('profile_isolation_validation.json',dict(status='PASS',requests=[len(prof),len(ev)],pairs=len(pairs),common_ids=0,normalized_or_substring_overlap=0,word_5gram_overlap=t_overlap,scope='local prompts and request IDs; not external provenance',split='by capture dataset, no step split',eval_router_use='SHA256 only'))
def classify():
    profile=get('profiling_dataset_manifest.json')['sources'][0]
    ids={r['request_id'] for r in profile['requests']}
    selected=defaultdict(list);seen=set()
    for r in lines(Path(profile['path'])/'router.jsonl'):
        l=r['layer'];req=r['token_id'];step=r['step']
        key=(req,step,l);assert req in ids and 0<=step<8 and 0<=l<48 and key not in seen
        assert len(set(r['expert_ids']))==len(r['expert_ids'])==len(r['expert_weights'])==8 and all(0<=b<128 for b in r['expert_ids'])
        assert abs(sum(r['expert_weights'])-1)<1e-6 and all(0<=w<=1 for w in r['expert_weights'])
        seen.add(key);selected[l].append(r['expert_ids'])
    assert len(seen)==3072
    f=[];rank=[];classes=[];summary=[]
    for l in range(48):
        counts=Counter(itertools.chain.from_iterable(selected[l]));assert sum(counts.values())==512
        order=sorted(range(128),key=lambda e:(-counts[e],e))
        assert order==sorted(reversed(range(128)),key=lambda e:(-counts[e],e))
        ties=Counter(counts[e] for e in order)
        for idx,e in enumerate(order,1):
            x=dict(layer_id=l,expert_id=e,activation_count=counts[e],activation_frequency=counts[e]/512,token_fraction=counts[e]/64,layer_selections=512,token_steps=64,source=profile['trace'],phase='Decode')
            f.append(x);r=dict(**x,rank=idx,tie_size=ties[counts[e]],zero=counts[e]==0)
            rank.append(r);classes.append(dict(**r,classification='HOT' if idx<=96 else 'COLD'))
        summary.append(dict(layer_id=l,zero=ties[0],tied_boundary=counts[order[95]]==counts[order[96]],cold_selections=sum(counts[e] for e in order[96:]),hot=96,cold=32))
    assert len({(r['layer_id'],r['expert_id']) for r in classes})==6144
    csvout('expert_frequency_profile.csv',sorted(f,key=lambda r:(r['layer_id'],r['expert_id'])))
    csvout('expert_frequency_ranking.csv',rank);csvout('hot_cold_classification.csv',classes);csvout('classification_by_layer.csv',summary)
    save('static_classification_config.yaml',dict(method='per_layer_frequency_ranking',hot_experts_per_layer=96,cold_experts_per_layer=32,tie_break='ascending Expert ID',dynamic_update=False,profile=profile['trace'],sha256=profile['manifest']['trace_sha256'],scope='REAL_DECODE_GATE_PILOT_ONLY'))
    save('classification_validation.json',dict(status='PASS',rows=len(seen),choices=24576,zeros=sum(r['zero'] for r in summary),tied_layers=sum(r['tied_boundary'] for r in summary),cold_choices=sum(r['cold_selections'] for r in summary),classes=dict(Counter(r['classification'] for r in classes)),repeat_order_equal=True,profile_scope='pilot only',classification_hash=sha(o/'hot_cold_classification.csv')))
if __name__=='__main__':audit();tensors();manifest();classify()

