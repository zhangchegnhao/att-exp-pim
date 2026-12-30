from util_final import *
import profile_importer as imp
m=imp.locked(D);src=D/'migration/00B-2';out=R/'profile_migration'
imp.tables(D,out)
orig=read(src/'source.json');assert read(out/'source.json')==orig
assert m['sha256']==orig['original_sha256']=='29f2a6b4836e32c9abdfe8e28d20db0c1e8320aaa815fe2a06266de46bb3d085'
for k,v in orig['converted_hashes'].items():assert sha(out/k)==sha(src/k)==v
iso=read(D/'dataset_isolation_report.json');assert iso['status']=='GO'
seen=set();sources=set()
for s,n in zip(['PROFILE','PROFILE_VALIDATION','EVALUATION'],[1024,64,260]):
 p=D/(s.lower()+'_manifest.jsonl');data=list(lines(p));assert len(data)==n and sha(p)==iso[s]['sha256']
 a={x['request_id'] for x in data};b={(x['dataset_name'],q['row']) for x in data for q in x['sample_id']}
 assert len(a)==n and not (a&seen or b&sources);seen|=a;sources|=b
assert m['profile_sha256']==iso['PROFILE']['sha256']
t=m['profile_requests']*31
sel=np.empty((48,t,8),np.uint8);count=[0]*48
for l,ids in imp.selections(D):
 assert len(set(ids))==8 and min(ids)>=0 and max(ids)<128
 sel[l,count[l]]=ids;count[l]+=1
assert count==[31744]*48
np.save(R/'profile_ids.npy',sel)
pair=np.empty((48,128,128),np.int64);freq=[]
for l,x in enumerate(sel):
 f=np.bincount(x.ravel(),minlength=128);freq.append(f)
 i,j=np.triu_indices(8,1);a=x.astype(np.int32);z=np.bincount((128*a[:,i]+a[:,j]).ravel(),minlength=128**2).reshape(128,128)
 pair[l]=z+z.T
 assert np.array_equal(pair[l].sum(1),7*f) and not pair[l].trace()
np.save(R/'cooccurrence.npy',pair)
freq=np.array(freq);assert (freq.sum(1)==253952).all()
save('imported_expert_cooccurrence_manifest.json',dict(shape=list(pair.shape),meaning='PROFILE Decode token pairs, symmetric, zero diagonal, [layer,i,j]',unordered=pair.sum()//2,sha256=sha(R/'cooccurrence.npy'),ordered_ids=sha(R/'profile_ids.npy'),source_files={b:read(D/'results/profiling/batches'/b/'done.json')['files']['DECODE_router.parquet'] for b in m['training_batches']}))
save('imported_profile_manifest.json',dict(lock=m,isolation=iso,overlap_request_and_source_rows=0,conversion=orig))
save('profile_count_validation.json',dict(status='PASS',tokens=count,per_layer=freq.sum(1),total=freq.sum(),identities=freq.size))
save('profile_schema_compatibility.json',dict(importer=sha(D/'profile_importer.py'),frequency='activation_count/(8*token_steps)',matches_migration=True,E3_input='ordered PROFILE selections only',pilot_used_for='comparison only'))
old={key(x):x for x in rows(O/'hot_cold_classification.csv')};official={key(x):x for x in rows(D/'hot_cold_classification.csv')}
cls=rows(out/'hot_cold_classification.csv');delta=[];ties=[]
for l,f in enumerate(freq):
 order=sorted(range(128),key=lambda e:(-int(f[e]),e))
 if f[order[95]]==f[order[96]]:ties.append([l,f[order[95]]])
 for i,e in enumerate(order):
  x=cls[l*128+i];k=l,e;c='HOT' if i<96 else 'COLD'
  assert key(x)==k and int(x['activation_count'])==f[e] and int(x['rank'])==int(official[k]['rank'])==i+1 and official[k]['classification']==x['classification']==c
  delta.append(dict(layer_id=l,expert_id=e,pilot=old[k]['classification'],current=c,old_count=old[k]['activation_count'],new_count=f[e],changed=int(old[k]['classification']!=c)))
write('old_new_classification_comparison.csv',delta)
for srcname,dest in [('hot_cold_classification','hot_cold_classification_verified'),('expert_frequency_profile','imported_expert_frequency')]:
 link('profile_migration/'+srcname+'.csv',dest+'.csv')
link('hot_cold_classification_verified.csv','hot_cold_classification.csv')
save('classification_identity_validation.json',dict(status='PASS',matched=len(delta),classes=Counter(x['current'] for x in delta),changed=sum(x['changed'] for x in delta),zero=np.sum(freq==0),boundary_ties=ties,zero_boundary=sum(n==0 for _,n in ties),stability_source='profile_validation_results.json',stability=read(D/'profile_validation_results.json')['history'][-1]))
save('classification_source_manifest.json',orig)
