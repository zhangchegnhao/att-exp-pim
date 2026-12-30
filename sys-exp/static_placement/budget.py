from common2 import *
from contextlib import ExitStack
def run():
    segs=defaultdict(lambda:defaultdict(Counter))
    for r in rows(o/'physical_address_mapping.csv'):
        i=int(r['start'])//bank
        c=segs[r['case']][i]
        c[r['role']+'_B']+=int(r['payload_B']);c['pad_B']+=int(r['padding_B'])
        c['allocated_B']+=int(r['allocated_B'])
    md=defaultdict(Counter)
    for n in scenarios:
        for file in ('normal_weight_mapping','runtime_workspace_budget','expert_directory'):
            for x in rows(o/(file+'.csv')):
                a=int(x.get('metadata_address') or x[n+'_address']);i=a//bank;k=registry[i]['kind']
                assert registry[i]['bank_uid']==(x.get('metadata_bank') or x['bank_uid'])
                pos=a%bank-caps[n][k]['usable_per_bank_B']
                assert pos==md[n][i]
                md[n][i]+=int(x['metadata_B'])
                assert md[n][i]<=page
    desc={(x['case'],int(x['stack_id'])*64+int(x['slice_id'])):int(x['descriptor_B']) for x in rows(o/'kv_descriptor_budget.csv')}
    groups={int(x['bank_start']):x for x in rows(o/'expert_ecg_mapping.csv')}
    totals=[];robust=[];cases=get('kv_capacity_validation.json')['cases']
    keys='raw_B loss_B effective_B align_loss_B tail_B metadata_B usable_B HOT_B NON_EXPERT_B WORKSPACE_B COLD_B KV_B pad_B allocated_B free_B EXP_non_slot_B'.split()
    def record(name,scope,k,uid,v,d='',lim=''):
        return dict(scenario=name,case=case,kind=k,scope=scope,uid=uid,**{a:v[a] for a in keys},descriptor_SRAM_B=d,descriptor_limit_B=lim,utilization=v['allocated_B']/v['usable_B'])
    with ExitStack() as ctx:
        writers={}
        def emit(name,r):
            if name not in writers:
                w=csv.DictWriter(ctx.enter_context(open(o/(name+'_capacity_report.csv'),'w',newline='')),fieldnames=list(r))
                w.writeheader();writers[name]=w
            writers[name].writerow(r)
        for name,work in itertools.product(scenarios,cases):
            case=work['case'];by=defaultdict(Counter);me=defaultdict(int);limits=defaultdict(int);minfree={}
            for i,r in enumerate(registry):
                k=r['kind'];c=caps[name][k];st=i//1024;sl=i//16
                x=Counter(raw_B=bank,loss_B=c['loss_B']//128,effective_B=c['effective_B']//128,align_loss_B=c['alignment_B']//128,tail_B=page,metadata_B=md[name][i],usable_B=c['usable_per_bank_B'])
                x.update(segs['ALL'][i]);x.update(segs[case][i])
                x['free_B']=x['usable_B']-x['allocated_B']
                assert x['effective_B']==bank-x['loss_B']==x['usable_B']+page+x['align_loss_B']
                assert x['free_B']>=0 and x['allocated_B']==sum(x[a] for a in keys[7:13])
                if k=='EXP':
                    g=groups[i//4*4];assert x['COLD_B']==int(g['slots'])*slotsize
                    x['EXP_non_slot_B']=x['usable_B']%slotsize
                    assert x['free_B']>=x['EXP_non_slot_B']
                minfree[k]=min(minfree.get(k,bank),x['free_B'])
                rec=record(name,'bank',k,r['bank_uid'],x)
                emit('per_bank',rec);emit(k.lower()+'_bank',rec)
                paths=[('stack','ALL',f'S{st}'),('die',k,f"S{st}.D{r['die_id']}"),('slice',k,f"S{st}.SL{sl%64}"),('system',k,k),('system','ALL','ALL')]
                if k=='EXP':paths.append(('ecg',k,g['ecg_uid']))
                for key in paths:
                    by[key].update(x)
                    if k=='ATT' and i%16==0:
                        me[key]+=desc[case,sl];limits[key]+=131072
            for key,x in by.items():
                scope,k,uid=key
                assert me[key]<=limits[key]
                rec=record(name,scope,k,uid,x,me[key],limits[key])
                if scope=='system':totals.append(rec)
                else:
                    if scope=='ecg':
                        assert x['COLD_B']%9437184==0 and x['COLD_B']//9437184<=6
                        rec.update(slots_used=x['COLD_B']//9437184,slots_limit=6)
                    emit('per_'+scope,rec)
            key='system','ALL','ALL';x=by[key]
            assert x['KV_B']==work['logical_B'] and me[key]==work['descriptor_B']
            assert x['HOT_B']+x['COLD_B']+x['NON_EXPERT_B']==61064245248 and x['metadata_B']==592128+1536*112
            assert x['allocated_B']==61064245248+311046144+2744320+work['allocated_B']
            robust.append(dict(scenario=name,case=case,batch=work['batch'],prompt=work['prompt'],stacks=6,classification_sha256=sha(o/'hot_cold_classification.csv'),**{k+'_min_free_B':v for k,v in minfree.items()},descriptor_min_free_B=131072-work['peak_descriptor_B'],allocated_B=x['allocated_B'],free_B=x['free_B'],banks=6144,ecgs=len(groups),result='PASS'))
    csvout('full_model_capacity_budget.csv',totals);csvout('placement_robustness_results.csv',robust)
    neg=[]
    for r in rows(z/'cold_expert_capacity_interval.csv'):
        if r['stacks']=='5' and r['workspace']=='prompt_workspace':
            cap=caps[r['scenario']]['Normal']['usable_B']*20
            need=61064245248-1536*9437184+311046144+2744320
            assert need>cap and int(r['cold_min'])>int(r['cold_max']) and 5*16<96
            neg.append(dict(scenario=r['scenario'],normal_deficit_B=need-cap,available_EXP_slices=80,required_EXP_slices=96,previous_min=int(r['cold_min']),previous_max=int(r['cold_max']),result='REJECTED'))
    assert len(neg)==3
    save('five_stack_negative.json',neg)
if __name__=='__main__':run()
