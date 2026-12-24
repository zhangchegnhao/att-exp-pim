"""Reconstruct conservation and ownership from serialized files, independently of timing."""
from collections import Counter,defaultdict
import csv,json,re
from dataclasses import fields
from xml.etree import ElementTree
from PIL import Image
from .placement import AttentionWorkload
from .campaign import uid


def validate(d,final=False):
    def rows(k):
        with (d/(k+'.csv')).open() as f:
            yield from csv.DictReader(f)
    def read(k):
        return json.loads((d/(k+'.json')).read_text())
    def raw(k):
        return rows('raw/'+k)
    plans=read('mapping_plans/all')
    axis=read('raw/axes')
    by={r['id']:r for r in raw('performance')}
    assert set(by)==set(plans)=={x['id'] for v in axis.values() for x in v}
    assert len(by)==sum(1 for _ in raw('performance'))
    case=set()
    for name,z in axis.items():
        for r in z:
            k=r.pop('case_id')
            assert k==uid([name,r]) and k not in case
            case.add(k)
    requests=defaultdict(dict)
    for row in raw('request_completion'):
        assert int(row['completion'])==int(row['arrival'])+int(row['latency'])
        assert int(row['wait'])>=0
        requests[row['id']][int(row['request'])]=int(row['completion'])
    allocated=Counter()
    reads=Counter()
    macs=Counter()
    for r in raw('bank_allocation'):
        i,b=r['id'],int(r['bank'])
        allocated[i,b]=int(r['allocated'])
        assert allocated[i,b]<=int(r['capacity'])
        reads[i]+=int(r['read_B'])
        macs[i]+=int(r['macs'])
    extents=defaultdict(list)
    for x in raw('kv_placement'):
        i=x['id']
        b=int(x['bank'])
        k=int(x['block'])
        j=int(x['kv'])
        r=int(x['request'])
        w=plans[i]['workload']
        base=int(x['K'])-b*16777216
        assert 0<=base and base%(w['dim']*128)==0 and int(x['V'])==int(x['K'])+64*w['dim']
        assert int(x['bg'])==b//4 and int(x['local_bank'])==b%4
        L=w['lengths'][r] if w['lengths'] else w['length']
        assert int(x['valid'])==min(32,L-32*k)
        extents[i].append([r,j,k,b,base])
    total=Counter()
    for i,z in by.items():
        w=plans[i]['workload']
        p=plans[i]['plan']
        hw=plans[i]['hardware']
        assert uid([{f.name:w[f.name] for f in fields(AttentionWorkload)},p,hw])==i
        def val(k):return int(z[k])
        sizes=w['lengths'] or [w['length']]*w['batch']
        assert val('useful_macs')==val('macs')==macs[i]==2*w['hq']*w['dim']*sum(sizes)
        assert val('logical_kv')==4*w['hkv']*w['dim']*sum(sizes)
        assert val('read_bytes')==32*val('RD')==reads[i]
        assert val('cycles')==val('increment')+val('local_only')==val('tail')+val('T_last_local_state')==max(requests[i].values())
        assert len(requests[i])==w['batch']
        assert extents[i]==p['extents']
        keyset={(r,j,k) for r,L in enumerate(sizes) for j in range(w['hkv']) for k in range((L+31)//32)}
        owners=set()
        used=set()
        for r,j,k,b,addr in extents[i]:
            keyset.remove((r,j,k))
            order=p['groups'][r*w['hkv']+j]
            slot=k%len(order) if p['shard']=='cyclic' else k*len(order)//((sizes[r]+31)//32)
            assert order[slot]==b and (b,addr) not in used and addr+128*w['dim']<=allocated[i,b]
            owners.add((r,j,b))
            used.add((b,addr))
        assert not keyset and len(used)*128*w['dim']==val('allocated_B')==val('logical_kv')+val('padding_B')
        assert len(owners)*w['G']==val('state_count')==val('heads')+val('bg_merges')+val('pch_merges')
        assert val('heads')==w['batch']*w['hq']
        assert val('state_payload')==val('state_packets')*4*(w['dim']+2)
        assert val('state_physical')==val('state_payload')+val('padding')+val('header_bytes')
        assert val('fifo_peak')<=hw['fifo'] and val('pcontext_peak')<=hw['pcontexts'] and val('remote_peak')<=hw['remote']
        for f in 'useful pu_busy command_util supply_util fairness pch_bus_util srnu_util fifo_occupancy'.split():
            assert 0<=float(z[f])<=1+1e-12,(i,f,z[f])
        total.update(points=1,heads=val('heads'),requests=w['batch'],states=val('state_count'),pages=len(used))
    for rec in raw('trace_replay'):
        held=set()
        outputs=set()
        stop=Counter()
        count=Counter()
        for e in rows('traces/'+rec['trace']):
            k=e['event']
            count[k]+=1
            if k.startswith('CREDIT_'):
                key=e['pool_id'],e['slot']
                if k=='CREDIT_ALLOCATE':
                    assert key not in held
                    held.add(key)
                else:held.remove(key)
            if e.get('link') and e.get('duration'):
                assert stop[e['link']]<=int(e['cycle'])
                stop[e['link']]=int(e['cycle'])+int(e['duration'])
            if k=='FINAL_OUTPUT_READY':
                assert int(e['coverage'],16)==(1<<129)-1 and e['head'] not in outputs
                outputs.add(e['head'])
        assert len(outputs)==8 and not held and sum(count.values())==int(rec['events'])
        assert count['NORMALIZATION_COMPLETE']==8 and count['REDUCTION_COMPLETE']==24
        total.update(trace_events=sum(count.values()),credits=count['CREDIT_FREE'])
    for k in ('functional_regression','calibration','api_replay','deployment_replay'):
        items=list(raw(k))
        assert items and all(x['passed']=='True' for x in items)
        total[k]=len(items)
    for k in ('decode','iso_layout'):
        step=Counter()
        for r in raw(k+'_steps'):
            step[r['id']]+=int(r['step_cycles'])
        for r in raw(k):
            if r['kind']=='static':continue
            assert int(r['total'])==step[r['id']]+int(r['drain'])+int(float(r['migration']))
            total['decode_sequences']+=1
    contention=read('mapping_plans/schedule_contention')
    for x in raw('schedule_contention'):
        cfg=contention[x['id']]
        req=cfg.pop('requests')
        assert uid(cfg)==x['id'] and max(r['completion'] for r in req)==int(x['cycles'])
        total['contention_cases']+=1
    doc=(d/'ATT-EXP-05_report.md').read_text()
    assert len(re.findall(r'^## \d+\.',doc,re.M))==33
    for f in re.findall(r'\]\(([^)]+)\)',doc):
        if final or f not in ('manifest.json','frozen_audit.json','conservation_audit.json'):assert (d/f).is_file(),f
    for p in (d/'figures').glob('*.png'):
        Image.open(p).verify()
        ElementTree.parse(p.with_suffix('.svg'))
        assert p.with_suffix('.csv').stat().st_size>40
        total['figures']+=1
    assert total['figures']==25
    return dict(passed=True,case_ids=len(case),**total)


if __name__=='__main__':
    import sys
    from pathlib import Path
    from att_dram.experiments.run_att_exp_05 import inventory,digest,sha,files
    d=Path(sys.argv[1])
    assert __debug__
    v=validate(d,True)
    assert v==json.loads((d/'conservation_audit.json').read_text())
    m=json.loads((d/'manifest.json').read_text())
    frozen,src=inventory()
    actual=files(d)
    actual.pop('manifest.json')
    assert m['passed'] and actual==m['output_sha256'] and src==m['source_sha256']
    assert digest(src)==m['source_digest'] and digest(frozen)==m['frozen']['after']==m['frozen']['before']
    if len(sys.argv)>2:assert frozen==json.loads(Path(sys.argv[2]).read_text())
    print(v,len(actual),len(frozen),digest(frozen))
