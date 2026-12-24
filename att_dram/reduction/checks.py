"""Acceptance gates. Every test uses the read-only 00–03 implementations."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
import csv, json, math
from experiments.common import write_csv
from att_dram.memory.settings import BASE
from att_dram.memory.checks import replay, baseline
from att_dram.experiments.audit import sha
from att_dram.pipeline.resources import ledger
from .model import Model
from .state import StateDescriptor


def numeric(s,diagnostics):
    import torch
    from att_dram.functional.pu import tree as adder_tree, words, accumulate
    from att_dram.functional.smu import State, fold, pairwise, merge, empty
    from att_dram.functional.softmax import bg_softmax
    from att_dram.functional.reference import reference
    from att_dram.functional.srnu import normalize
    from att_dram.experiments.metrics import metrics
    torch.set_num_threads(1)
    torch.manual_seed(s['matrix']['seed'])
    tol=json.loads((BASE/'results'/s['previous'][0]/'manifest.json').read_text())['configuration']['tolerances']
    for n,g in [(2,1),(3,2),(4,4),(8,8),(16,16),(16,32),(16,64)]:
        length=32*n-3
        q=torch.randn(1,g,128).half()
        key,v=torch.randn(2,1,1,length,128).half()
        for case in ['normal','masked','extreme','empty','tied']:
            valid=torch.ones(1,length,dtype=torch.bool)
            if case=='masked':
                valid[:,::3]=False
                valid[:,32:64]=False
            if case=='empty':
                valid.zero_()
            k=key*256 if case=='extreme' else key*0 if case=='tied' else key
            golden=reference(q,k,v,valid)
            # Vectorize the 00 Temporal PU tree over heads, preserving FP32 word order.
            score=accumulate(adder_tree(words(q.float()[:,:,None,:]*k.float(),16)))/math.sqrt(128)
            ref=golden
            if case=='extreme':
                # Cancellation in QK is outside the reduction datapath. Preserve the
                # upstream FP32 discrepancy, then use a matched-score FP64 oracle.
                flat=torch.cat([q.float()@k[:,0,i:i+32].float().transpose(1,2)/math.sqrt(128)
                                 for i in range(0,length,32)],-1)
                diagnostics.append(dict(group=g,stage='torch matmul QK',**metrics(flat.double().softmax(-1)@v[:,0].double(),golden,tol,'fp32')))
                matched=score.double().softmax(-1)@v[:,0].double()
                diagnostics.append(dict(group=g,stage='QK rounding only',**metrics(matched,golden,tol,'fp32')))
            for w in ['fp32','fp16']:
                def check(y,mode,fp16=False):
                    r=metrics(y,ref,tol,'fp16' if fp16 else w)
                    if case=='extreme':
                        diagnostics.append(dict(group=g,stage=mode+' matched score',weight=w,**metrics(y,matched,tol,'fp16' if half else w)))
                    assert r['passed'],(mode,g,case,w,r)
                    return dict(oracle='00_fp64',group=g,banks=n,length=length,distribution=case,weight=w,
                                output='fp16' if fp16 else 'fp32',method=mode,**r)
                blocks=[]
                for i in range(0,length,32):
                    a=slice(i,i+32)
                    m,l,weights=bg_softmax(score[:,:,a],valid[:,a],SimpleNamespace(weight=w,round_sum=True))
                    blocks.append(State(0,tuple(range(g)),m,l,accumulate(adder_tree(words(weights.float()[:,:,None,:]*v[:,:,a].float().transpose(-2,-1),16)))))
                if case=='extreme':
                    assert (weights==0).any()
                e=empty(1,128,0,tuple(range(g)))
                assert torch.equal(merge(e,blocks[0],2).o,blocks[0].o)
                for tag,st in [('ordinary',fold(blocks,2,False)),('linear',fold(blocks,2)),
                               ('reverse',fold(reversed(blocks),2)),('binary',pairwise(blocks,2)),
                               ('cross_pch',merge(fold(blocks[::2],2),fold(blocks[1::2],2),4))]:
                    yield check(normalize(st),tag)
                if g>16 and case not in ('normal','extreme'):
                    continue
                values={(b,h):State(0,(h,),st.m[:,h:h+1],st.l[:,h:h+1],st.o[:,h:h+1])
                        for b,st in enumerate(blocks) for h in range(g)}
                for design,tree,norm,half in [('R0','binary','division',False),('R1','binary','multiply',False),
                       ('R2','load','multiply',False),('R3','ready','fma',False),('R3','binary','multiply',True)]:
                    model=Model(s,dict(group=g,active=min(g,4),participants=n,level=1,length=length,
                        arrivals=[(b*71)%139 for b in range(n)],design=design,tree=tree,norm=norm,
                        fp16_out=half),values=values)
                    model.run()
                    if case=='empty':
                        assert not model.m['cross_exp'] and model.m['empty_bypass']==(n-1)*g
                    out=torch.cat([model.results[0,0,h,0] for h in range(g)],1)
                    yield check(out,design+'_'+tree+'_'+norm,half)


def archived(s):
    return BASE/'results'/s['previous'][3]


def arrivals(s):
    at=Counter()
    with (archived(s)/'traces/smu_merge.csv').open() as f:
        for x in csv.DictReader(f):
            if x['event']=='SMU_COMPLETE':
                k=int(x['bank']),int(x['head'])
                at[k]=max(at[k],int(x['cycle']))
    assert len(at)==16
    return [at[b,h] for b in range(4) for h in range(4)]


def gates(s,exe,tmp,dest):
    rows=[]
    def ok(check,**kw):
        rows.append(dict(check=check,passed=True,**kw))
    for name in s['previous']:
        p=BASE/'results'/name
        m=json.loads((p/'manifest.json').read_text())
        assert m['passed'] and all(sha(p/k)==v for k,v in m['output_sha256'].items())
        assert all(sha(BASE.parent/k)==v for k,v in m['source_sha256'].items())
        ok(name,outputs=len(m['output_sha256']))
    for row in baseline(json.loads((BASE/'results'/s['previous'][2]/'resolved_config.json').read_text())):
        ok('01 '+row['mode'],**{k:v for k,v in row.items() if k!='passed'})
    diagnostics=[]
    cases=list(numeric(s,diagnostics))
    write_csv(dest/'raw/extreme_vs_fp64.csv',diagnostics)
    write_csv(dest/'raw/functional_regression.csv',cases)
    ok('A FP64 reference',cases=len(cases),elements=sum(x['elements'] for x in cases))
    x=StateDescriptor(0,0,0,0,0,0,0,0,1,1,True,1,0,-1)
    for prop in ('request','layer','head','kv','coverage'):
        try:
            x.join(replace(x,**{'coverage':2,prop:1}))
        except ValueError:
            ok('reject '+prop)
        else:
            raise AssertionError(prop)
    with (archived(s)/'raw/candidate_validation.csv').open() as file:
        old={x['arch']:x for x in csv.DictReader(file) if x['axis']=='balanced' and x['length']=='1024' and x['layout']=='D'}
    for a,t in [('A',50077),('D',49680)]:
        z=Model(s,dict(arch=a,participants=4,baseline=True),legacy=True)
        actual=z.run()
        counts=z.groups[0].stats.copy()
        for bank in z.banks:
            counts.update(bank.stats)
        res=ledger(s,z.c)
        result=dict(acg=actual,read_bytes=z.d.stats['read_bytes'],bank_bytes=res['bank_bytes'],bg_bytes=res['bg_bytes'])
        result.update({k:counts[k] for k in 'macs merges score_bytes weight_bytes scalar_bytes gamma_bytes'.split()})
        assert actual==t and all(v==int(old[a][k]) for k,v in result.items()),result
        ok('B 03 '+a,**result)
    ideal=dict(level=1,group=1,active=1,length=512,header=0,hop=0,ack=0,turnaround=0,ideal_gamma=True)
    for net in ['shared','peer']:
        z=Model(s,dict(ideal,participants=4,network=net),True)
        r=z.run()
        sends=[e for e in z.rows if e['event']=='STATE_TRANSFER_START' and e['dst']<16]
        assert len(sends)==3 and all(e['duration']==33 and e['physical']==528 and e['payload']==520 for e in sends)
        ops=[e for e in z.rows if e['event']=='REDUCTION_FMA_ISSUE']
        assert len(ops)==3 and all(e['duration']==65 and e['ops']==129 for e in ops)
        assert r['depth']==2 and r['bank_bank']==1560
        if net=='peer':
            assert ops[0]['cycle']==ops[1]['cycle']
        ok('C/D/E '+net,state_beats=33,physical=528,issue=65,ops=129,depth=2,tree_beats=99,
            first=ops[0]['cycle'],second=ops[1]['cycle'],total=r['T_coupled'])
        write_csv(dest/'traces'/('ideal_'+net+'.csv'),sorted(z.rows,key=lambda e:e['cycle']))
    z=Model(s,ideal)
    r=z.run()
    assert (r['bg_merges'],r['pch_merges'],r['state_count'],r['heads'],r['bank_bank'],r['bg_pch'])==(12,3,16,1,6240,2080)
    ok('F 16 banks',bg=12,pch=3,payload=r['state_payload'],physical=r['state_physical'])
    for design in ('R0','R1','R2','R3'):
        z=Model(s,dict(design=design,length=512,group=8,remote=1,pcontexts=1,fifo=1),True)
        r=z.run()
        exp=Counter()
        for e in sorted(z.rows,key=lambda e:e['cycle']):
            if e['event'] in ('EXP','GAMMA_EXP','REDUCTION_EXP'):
                bg=e['src']-16 if e['event']=='REDUCTION_EXP' else e['bg']
                assert exp[bg]<=e['cycle']
                exp[bg]=e['cycle']+e['duration']
        assert z.d.peak<=z.d.limit
        commands=replay(exe,tmp,z.d.trace)
        ok('G '+design,commands=commands,completed=len(z.final),total=r['T_coupled'],fifo=r['fifo_peak'],
           pcontexts=r['pcontext_peak'],remote=r['remote_peak'])
    write_csv(dest/'raw/calibration.csv',rows)
    print('PASS gates',len(cases),'numeric cases,',len(rows),'checks',flush=True)
