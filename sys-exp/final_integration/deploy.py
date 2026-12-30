from util_final import *
import common2,prepare
assert common2.o==R
prepare.audit();prepare.tensors()
text=(J/'weights.py').read_text()
line=next(x for x in text.splitlines() if 'pilot_8x8' in x)
# Retain placement code verbatim. Feed only ordered PROFILE rows, audit every original assign call.
text=text.replace(line,"        selected=dict(enumerate(ordered.tolist()))").replace('REAL_DECODE_GATE_PILOT','PROFILE_DECODE')
(R/'weights_input_adapter.py').write_text(text)
ordered=np.load(R/'profile_ids.npy')
ns=dict(ordered=ordered,__name__='weights_input_adapter')
exec(compile(text,'weights_input_adapter.py','exec'),ns)
orig=ns['assign'];pairs=np.load(R/'cooccurrence.npy');calls=[]
def audited(policy,n,cap,freq,pair):
 if len(freq)==16:
  idx=len(calls)//2;l,g=divmod(idx,2)
  members=[e for e in range(128) if ns['lookup'][l,e]['classification']=='COLD'][16*g:16*g+16]
  assert np.array_equal(pair,pairs[l][np.ix_(members,members)])
  assert (policy,n,cap)==('E3',4,6)
  calls.append(dict(layer=l,group=g,members=members,frequency=freq,pair=pair))
 return orig(policy,n,cap,freq,pair)
ns['assign']=audited;ns['place_cold']();ns['normal']()
assert len(calls)==192
save('e3_profile_inputs.json',calls[::2])
save('e3_algorithm_protection.json',dict(source={str(p):sha(p) for p in [J/'weights.py',J/'prepare.py',Path('expert_die_sim/placement.py'),Path('expert_die_sim/workload.py'),Path('expert_sim/mapping.py')]},adapter=sha(R/'weights_input_adapter.py'),changes=['PROFILE ordered selections','profile label'],input_only='PROFILE_DECODE',EVALUATION=False,duplicate_calls=96,verified_pairs=True))
old=Path(os.environ['PRIOR'])
prev={key(x):x for x in rows(old/'cold_expert_placement.csv')}
now={key(x):x for x in rows(R/'cold_expert_placement.csv')}
def loc(x):return x['ecg_uid']+'.'+x['slot'] if x else ''
changes=[dict(layer_id=k[0],expert_id=k[1],pilot=loc(prev.get(k)),current=loc(now.get(k)),change='ADDED' if k not in prev else 'REMOVED' if k not in now else 'MOVED' if loc(prev[k])!=loc(now[k]) else 'UNCHANGED') for k in sorted(prev.keys()|now.keys())]
write('placement_delta.csv',changes)
groups=rows(R/'expert_ecg_mapping.csv');assert len({g['ecg_uid'] for g in groups})==384
for g in groups:
 a=json.loads(g['expert_ids']);l=int(g['layer_id']);g['within_ECG_unordered_pairs']=pairs[l][np.ix_(a,a)].sum()//2
 assert all(now[l,e]['ecg_uid']==g['ecg_uid'] for e in a)
write('ecg_profile_load.csv',groups)
assert len(now)==1536 and len({(r['stack_id'],r['die_id']) for r in now.values()})==12
save('e3_placement_validation.json',dict(**read(R/'exp_placement_validation.json'),delta=Counter(x['change'] for x in changes),within_ecg_pairs=sum(x['within_ECG_unordered_pairs'] for x in groups)))
import lifecycle,kv,physical,budget
kv.test();physical.map_all();budget.run()
link('expert_weight_fragment_mapping.csv','cold_expert_weight_mapping.csv');link('kv_cache_placement.csv','kv_cache_mapping.csv')
