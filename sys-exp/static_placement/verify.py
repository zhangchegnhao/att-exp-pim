from common2 import *
from expert_die_sim.placement import topology,Residency
def check():
    for filename in base['die_models']:
        assert sha(o/'regression'/filename)==sha(z/filename)
        (o/filename).write_bytes((o/'regression'/filename).read_bytes())
    # All local groups, not just the first stack. The tighter 1B limits override raw slot size.
    neg=Counter()
    for r in rows(o/'expert_ecg_mapping.csv'):
        for n in scenarios:
            for i in range(int(r['bank_start']),int(r['bank_start'])+4):
                validate(i*bank+5*slotsize,slotsize,'EXP',n)
                neg[n]+=reject(validate,i*bank+6*slotsize,slotsize,'EXP',n)
    assert set(neg.values())=={1536}
    # Metadata address and tensor consistency, diagnostic on allocated ranges.
    hot=rows(o/'hot_expert_placement.csv');cold=rows(o/'cold_expert_placement.csv')
    assert len({(x['layer_id'],x['expert_id']) for x in hot+cold})==len(hot+cold)==6144
    assert all(len({x['stack_id'] for x in cold if int(x['layer_id'])==l})==1 for l in range(48))
    gr=rows(o/'expert_ecg_mapping.csv')
    assert len({r['ecg_uid'] for r in gr})==384 and len({(r['stack_id'],r['die_id']) for r in gr})==12
    assert all(r['slots']=='4' for r in gr)
    for n in ('classification','normal_placement','exp_placement','model_parameter','profile_isolation','kv_lifecycle','kv_capacity','address_alias','synthetic'):
        assert get(n+'_validation.json')['status']=='PASS'
    assert get('dispatch_validation_results.json')['status']=='PASS'
    assert get('multi_stack_interface_validation.json')['completed']==9216
    assert all(x['status']=='PASS' for x in get('kv_capacity_validation.json')['cases'])
    assert all(x['result']=='REJECTED' for x in get('five_stack_negative.json'))
    robust=rows(o/'placement_robustness_results.csv')
    assert len(robust)==18 and all(x['result']=='PASS' for x in robust)
    for scope,count in [('stack',6),('die',48),('slice',384),('ecg',384),('bank',6144)]:
        sub=defaultdict(Counter)
        with (o/('per_'+scope+'_capacity_report.csv')).open() as f:
            for r in csv.DictReader(f):
                vals=sub[r['scenario'],r['case']]
                vals['n']+=1
                for k in ['allocated_B','usable_B','free_B','metadata_B']:vals[k]+=int(r[k])
        for r in rows(o/'full_model_capacity_budget.csv'):
            if r['kind']!=('EXP' if scope=='ecg' else 'ALL'):continue
            v=sub[r['scenario'],r['case']]
            assert v['n']==count and all(v[k]==int(r[k]) for k in v if k!='n')
    save('cross_checks.json',dict(status='PASS',local_seventh_slot_rejects=neg,rollups='all five scopes x 18 cases',cold_stack_count_per_layer=1,hot_stacks_per_layer=6))
    reg=get('regression/legacy/b0/regression_results.json')
    a=get('regression/legacy/replay_comparison.json');b=get('regression/matches.json')
    log=(o/'regression/legacy/logs/regression.log').read_text()
    assert reg['status']==a['status']=='PASS' and a['matches']==33 and len(b)==27
    assert log.count('MATCH ')==18 and sum(reg['tests'].values())==460
    assert all(r['equal'] for r in reg['legacy']['att']) and all(r['all_records_stats_links_equal'] for r in reg['legacy']['exp'])
    assert reg['mock_events']==58953
    save('regression_results.json',dict(status='PASS',tests=reg['tests'],ATT_cases=len(reg['legacy']['att']),EXP_cases=len(reg['legacy']['exp']),mock_events=reg['mock_events'],B0_matches=18,B1A_matches=a['matches'],B1B_matches=len(b),scope='separate rebuild, matched deterministic subsets',log='regression/legacy/logs/regression.log'))
if __name__=='__main__':check()
