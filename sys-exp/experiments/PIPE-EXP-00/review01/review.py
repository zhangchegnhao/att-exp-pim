"""Read only the published PIPE-EXP-00 ledgers. No scheduling or model fitting."""
import csv, gzip, json, hashlib, sys
from collections import Counter, defaultdict
from itertools import groupby, product
from pathlib import Path

old = Path(__file__).resolve().parent.parent / 'run01'
out = Path(sys.argv[1])
assert out.resolve() != old and __debug__
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def get(name):
    return json.loads((old / (name+'.json')).read_text())
def rows(name):
    with (old / (name+'.csv')).open() as f:
        yield from csv.DictReader(f)
def save(name, records):
    with (out / (name+'.csv')).open('w') as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)

def audit():
    assert digest(old/'artifact_checksums.sha256')=='7e43482f7b5a91cecabd1f7e0ea5e8af08a335feb833256a77e4c8d77bb5ed9c'
    assert len((old/'artifact_checksums.sha256').read_text().splitlines())==133
    assert get('regression_results')['freeze_sha256']==digest(old.parents[2]/'freezes/Hetero-PIM-Base-v1/artifact_checksums.sha256')
    for file in (old/'before').iterdir():
        assert digest(file)==digest(old/'after'/file.name)
    for checks,n in [(get('deterministic_outputs'),81),(get('repeat_check')['sha256'],26)]:
        assert len(checks)==n and all(digest(old/k)==v for k,v in checks.items())
    assert len(get('integration_readiness'))==9 and len(list((old/'figures').glob('*.png')))==10
    cases=get('native_concurrency_validation')['cases']
    assert Counter((r['group'],r['case']) for r in cases)==Counter(product("ABCDEFGHIJ",['normal','conflict','late']))
    pairs=defaultdict(list)
    split=defaultdict(set)
    for r in rows('concurrent_model_validation'):
        split[r['split']].add(r['sequence'].split('-')[0]+'-'+r['sequence'].split('-')[1])
        if r['split']=='blind':
            pairs[r['sequence'],r['wave']].append(r)
    assert split['train'].isdisjoint(split['blind']) and len(pairs)==696
    order=Counter()
    for group in pairs.values():
        a,b=group
        if a['op']=='EXP':
            x,y=(int(a[k+'_end'])-int(b[k+'_end']) for k in ('native','model'))
            order['tie_split' if x==0 and y else 'inverted' if x*y<0 else 'preserved' if x*y>0 or x==y else 'other']+=1
    assert order==get('wave_metrics')['EXP_pairs']
    return dict(archive_sha256=digest(old/'artifact_checksums.sha256'),cases=len(cases),blind_waves=len(pairs),EXP_pairs=order)

def idle_gaps(spans,start,end):
    prev=start
    for lo,hi in spans:
        assert prev<=lo<hi<=end
        if lo>prev:
            yield prev,lo
        prev=hi
    if end>prev:
        yield prev,end

def layer(key, group, buffers, witness, previous):
    b,s,l=key
    counts=list(map(int,witness['request_cold_rows'].split(',')))
    n=len(counts)
    times=[0]*n
    observed=[0]*n
    owners={i for i,v in enumerate(counts) if v}
    gpu={}
    ops=defaultdict(list)
    exp=defaultdict(list)
    att_ids=set()
    spans=defaultdict(list)
    other_att=0
    earlier=set()
    if previous:
        earlier={i for i,t in enumerate(map(int,previous['request_marker_ps'].split(',')))
                 if t<previous['last_marker_ps']}
    next_demand=0
    for _,wave in groupby(group,lambda r:r[9]):
        part=list(wave)
        r=part[0]
        op=r[3]
        start=int(r[14])
        end=max(int(x[15]) for x in part)
        assert len(part)==int(r[11]) and all(x[14]==r[14] and x[3]==op for x in part)
        if r[4]=='GPU':
            gpu[int(r[2])]=(op,start,end)
            ops[op].append((start,end))
            spans['GPU'].append((start,end))
        elif op=='EXP':
            spans['EXP'].append((start,end))
            for x in part:
                node=int(x[2])
                assert int(x[8])==len(exp[node])
                exp[node].append((int(x[7]),int(x[17])))
        else:
            assert op==('ATT' if s else 'PAGE')
            att_ids.update(int(x[7]) for x in part)
            spans['ATT'].append((start,end))
            next_demand+=max([int(x[15])-start for x in part if int(x[7]) in earlier]+[0])
            # In a fixed wave, count the union of branches with a different cold owner.
            other_att+=max([int(x[15])-start for x in part if owners-{int(x[7])}]+[0])
    assert att_ids==set(range(n))
    if previous:
        assert earlier<=att_ids
        previous['next_ATT_early_union_ps']=next_demand
    assert len(exp)==len(buffers)==len(ops['ExpertReturnCast'])==len(ops['ColdInputCast'])
    hot=(ops['HotExpert'] or ops['Gather'])[-1][1]
    queued_casts=0
    for item in buffers:
        node=int(item['node'])
        chain=exp.pop(node)
        assert len(chain)==int(item['rows']) and all(e==int(item['expert']) for e,_ in chain)
        release=int(item['release'])
        if chain[-1][1]!=release:
            assert (chain[-1][1],release) in ops['ExpertReturnCast']
            queued_casts+=1
        pre=gpu[node-2]
        post=gpu[node+2]
        assert pre[0]=='ColdInputCast' and post[0]=='ExpertReturnCast' and post[1]==release
        assert hot<=pre[1] and pre[2]==int(item['admit'])<chain[-1][1]<=post[1]
        for i,num in enumerate(map(int,item['per_request'].split(','))):
            observed[i]+=num
            if num:
                times[i]=max(times[i],post[2])
    assert not exp and counts==observed
    times=[t or hot for t in times]
    first,last=min(times),max(times)
    scatter,=ops['Scatter']
    combine,=ops['WeightedCombine']
    assert last<=scatter[0]<scatter[1]<=combine[0]<combine[1]<=ops['ResidualAdd'][-1][0]
    lo,hi=int(group[0][12]),int(group[-1][17])
    assert hi==ops['ResidualAdd'][-1][1]
    assert spans['ATT'][-1][1]<=ops['Router'][0][0]<ops['Gather'][0][1]<=hot
    assert not spans['EXP'] or hot<=spans['EXP'][0][0]
    row=dict(batch=b,step=s,layer=l,start_ps=lo,end_ps=hi,requests=n,cold_requests=len(owners),
             rows=sum(counts),queued_casts=queued_casts,hot_barrier_ps=hot,request_marker_ps=','.join(map(str,times)),
             first_marker_ps=first,last_marker_ps=last,earlier_requests=sum(t<last for t in times),
             earlier_with_cold=sum(times[i]<last for i in owners),spread_ps=last-first,
             exp_after_first_ps=sum(max(0,z-max(a,first)) for a,z in spans['EXP']),
             scatter_start_ps=scatter[0],combine_end_ps=combine[1],next_layer_start_ps='',next_ATT_early_union_ps='')
    assert row['exp_after_first_ps']<=last-first
    for k in ('GPU','ATT','EXP'):
        gaps=list(idle_gaps(spans[k],lo,hi))
        busy=sum(z-a for a,z in spans[k])
        assert sum(z-a for a,z in gaps)+busy==hi-lo
        a,z=max(gaps,key=lambda x:x[1]-x[0],default=(lo,lo))
        row.update({k+'_busy_ps':busy,k+'_idle_ps':hi-lo-busy,k+'_max_idle_start_ps':a,k+'_max_idle_end_ps':z})
    assert row['ATT_busy_ps']==int(witness['ATT_ps']) and row['EXP_busy_ps']==int(witness['EXP_ps'])
    row['old_ceiling_ps']=int(witness['conditional_ceiling_ps'])
    row['different_owner_ceiling_ps']=min(other_att,row['EXP_busy_ps'])
    assert 0<=row['different_owner_ceiling_ps']<=row['old_ceiling_ps']
    return row

def main():
    report=audit()
    refs={(r['batch'],int(r['step']),int(r['layer'])):r for r in rows('overlap_windows')}
    details=[]
    summary=[]
    for replay in get('full_replays'):
        b=replay['batch']
        buffers=defaultdict(list)
        for r in rows(b+'_buffers'):
            buffers[int(r['step']),int(r['layer'])].append(r)
        data={}
        with gzip.open(old/(b+'_waves.csv.gz'),'rt') as fp:
            reader=csv.reader(fp)
            next(reader)
            for (s,l),it in groupby(reader,lambda r:(int(r[0]),int(r[1]))):
                if l not in range(48):
                    continue
                key=(b,s,l)
                assert (s,l) not in data
                data[s,l]=layer(key,list(it),buffers.pop((s,l),[]),refs.pop(key),data.get((s,l-1)))
        assert not buffers and len(data)==768
        for (s,l),r in data.items():
            if l<47:
                r['next_layer_start_ps']=data[s,l+1]['start_ps']
                assert r['next_layer_start_ps']==r['end_ps']>r['last_marker_ps']
            details.append(r)
        for p in ['Prefill','Decode']:
            phase=[r for (s,l),r in data.items() if bool(s)==(p=='Decode')]
            edges=[r for r in phase if r['layer']<47]
            base=next(r for r in rows('potential_overlap_upper_bound') if r['batch']==b and r['phase']==p)
            total=sum(v for s,v in enumerate(replay['steps_ps']) if bool(s)==(p=='Decode'))
            old_ps=sum(r['old_ceiling_ps'] for r in phase)
            new_ps=sum(r['different_owner_ceiling_ps'] for r in phase)
            assert abs(old_ps/1e9-float(base['conditional_same_layer_core_ceiling_ms']))<1e-8
            summary.append(dict(batch=b,phase=p,grade=replay['grade'],bound_grade='ANALYTICAL_ONLY',
                edges=len(edges),cold_edges=sum(r['rows']>0 for r in edges),
                spread_edges=sum(r['spread_ps']>0 for r in edges),
                spread_with_early_cold_edges=sum(r['earlier_with_cold']>0 for r in edges),
                spread_sum_ms=sum(r['spread_ps'] for r in edges)/1e9,
                residual_EXP_ms=sum(r['exp_after_first_ps'] for r in edges)/1e9,
                next_ATT_early_union_ms=sum(r['next_ATT_early_union_ps'] for r in edges)/1e9,
                paired_volume_ms=sum(min(r['exp_after_first_ps'],r['next_ATT_early_union_ps']) for r in edges)/1e9,
                before_join_starts=sum(r['next_layer_start_ps']<r['last_marker_ps'] for r in edges),
                phase_ms=total/1e9,old_ceiling_ms=old_ps/1e9,different_owner_ceiling_ms=new_ps/1e9,
                different_owner_pct=100*new_ps/total))
    assert len(details)==4608 and not refs and sum(r['rows'] for r in details)==711123
    report.update(status='PASS',layers=len(details),boundaries=sum(r['edges'] for r in summary),
                  cold_rows=sum(r['rows'] for r in details),queued_casts=sum(r['queued_casts'] for r in details),
                  replay_executed=False)
    save('layer_intervals',details)
    save('boundary_summary',summary)
    (out/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':
    main()
