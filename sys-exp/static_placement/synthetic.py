from common2 import *
import weights
def run():
    ranked=[]
    for l in range(48):
        seq=weights.routes('W2',1024,8,1042+l,128)
        counts=Counter(itertools.chain.from_iterable(seq))
        assert all(len(set(g))==len(g)==8 for g in seq)
        for i,e in enumerate(sorted(range(128),key=lambda e:(-counts[e],e)),1):
            ranked.append(dict(profile='SYNTHETIC_W2',seed=1042+l,layer_id=l,expert_id=e,activation_count=counts[e],activation_frequency=counts[e]/8192,rank=i,classification='HOT' if i<=96 else 'COLD'))
    csvout('synthetic_classification.csv',ranked)
    weights.lookup={(x['layer_id'],x['expert_id']):x for x in ranked}
    weights.normal('synthetic_')
    selected={(int(x['layer_id']),int(x['expert_id'])) for x in rows(o/'synthetic_placement_control.csv')}
    assert selected=={k for k,x in weights.lookup.items() if x['classification']=='COLD'}
    assert get('synthetic_normal_placement_validation.json')==get('normal_placement_validation.json')
    assert sha(o/'synthetic_runtime_workspace_budget.csv')==sha(o/'runtime_workspace_budget.csv')
    for n in ['normal_weight_mapping','expert_weight_fragment_mapping']:
        def spans(prefix):
            return sorted((int(x['start']),int(x['stop']),int(x['tensor_offset_B'])) for x in rows(o/(prefix+n+'.csv')))
        if n=='normal_weight_mapping':assert spans('')==spans('synthetic_')
        else:
            ends=Counter()
            for a,b,_ in spans('synthetic_'):
                assert a%bank==ends[a//bank];ends[a//bank]+=b-a
                for sc in scenarios:validate(a,b-a,'EXP',sc)
    ecgs=rows(o/'synthetic_ecg_control.csv')
    assert sum(int(x['profile_choices']) for x in ecgs)==sum(weights.lookup[k]['activation_count'] for k in selected)
    save('synthetic_validation.json',dict(status='PASS',source='SYNTHETIC W2, 1024 x 48 x 8',scope='independent replacement placement; same workspace, KV and non-expert weights',identities=len(ranked),cold_selections=sum(int(x['profile_choices']) for x in ecgs),ecg_slots=Counter(int(x['slots']) for x in ecgs),peak_per_bank_B=max(ends.values())))
if __name__=='__main__':run()
