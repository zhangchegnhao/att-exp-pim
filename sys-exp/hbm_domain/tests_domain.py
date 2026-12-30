from core import *
from itertools import combinations
def contention():
    output=[];proof=[];mapping={};traces=[];buses=[]
    groups=[x for n in (1,2,3) for x in combinations(range(3),n)]
    for top in cfg['fixture_slice_ids']:
        for n,ps in enumerate(groups,1):
            case=f'R{n:02}';d=Domain(case+'_'+top,top,log=True,depth=cfg['test_depth'])
            backlog={p:list(range(8)) for p in ps};live={};done={};waits=Counter()
            while len(done)<8*len(ps):
                for p in ps:
                    if not backlog[p]:continue
                    i=backlog[p][0];a=d.base[p]+(i%2<<24)+(i//4<<10)+(i%4)*32
                    uid=lib.submit(p,a,0,0,10*p+i,32)
                    assert uid>=0
                    if uid:live[uid]=(p,i);backlog[p].pop(0)
                    else:waits[p]+=1
                d.advance(d.now+d.ck)
                for uid in list(live):
                    r=d.recv(uid)
                    if not r:continue
                    key=live.pop(uid)
                    assert key not in done
                    done[key]=r
                assert d.now<d.ck*10000
            s=d.drain();assert len(done)==s['accepted']==s['completed'] and sum(waits.values())==s['rejected']
            assert s['external_B']==(256 if 0 in ps else 0) and s['internal_B']==len(done)*32-s['external_B']
            spans={};ca=0;ca_ids=set()
            def reserve(k,x,y):
                assert y>x and x>=spans.get(k,0),(k,x,y,spans)
                spans[k]=y
            for r in sorted(done.values(),key=lambda x:x['start_ps']):
                z=decode(r['address']);p=r['port']
                assert z['die_type']==ty[p]
                reserve(z['bank_uid'],r['issue_ps'],r['visible_ps'])
                for k in (['data_bus_id','tsv_group_id'] if not p else ['local_pim_port_id']):
                    reserve(z[k],r['start_ps'],r['end_ps'])
                buses.append(dict(case=case,fixture=top,**r))
            for e in getcsv(d.log):
                ch=e['channel'];kind=e['resource'];b=int(e['bank']);z=decode(b<<24) if b>=0 else {}
                if kind=='CA' and e['action']!='WAIT':
                    reserve('CA'+ch,int(e['time_ps']),int(e['until_ps']));ca_ids.add(ch)
                if e['action']=='WAIT' and kind=='CA':ca+=1
                rid={'CA':'S0.C'+ch+'.CA','BANK':z.get('bank_uid'),'LOCAL':z.get('local_pim_port_id'),'DQ_TSV':z.get('data_bus_id')}.get(kind,z.get('bank_uid'))
                traces.append(dict(case=case,fixture=top,resource_id=rid,**e))
            if top=='independent':
                assert len(ca_ids)==len(ps)
                for p in ps:
                    vals=[done[p,i]['visible_ps'] for i in range(8)]
                    if len(ps)==1:mapping[p]=vals
                    assert vals==mapping[p]
                    proof.append(dict(case=case,port=p,identical_to_solo=True,visible_ps=vals))
            if len(ps)>1 and top!='independent':assert ca>0 and len(ca_ids)==1 and s['rejected']
            output.append(dict(case=case,fixture=top,participants='+'.join(ports[p] for p in ps),status='PASS',ca_denials=ca,
               finish_ps=max(r['visible_ps'] for r in done.values()),**s))
    lines('shared_resource_contention_trace.jsonl',traces)
    lines('logs/resource_requests.jsonl',buses)
    table('cross_domain_resource_tests.csv',output)
    dump('resource_isolation_validation.json',dict(status='PASS',independent=proof))
    dump('resource_arbitration_validation.json',dict(status='PASS',checks='CA + per-bank + DQ/TSV + local port intervals, FIFO retries, per-channel maximum',
        combinations=len(output),overlaps=0,lost=0,duplicate=0))
    dump('internal_external_traffic_tests.json',dict(status='PASS',fixtures=output,scope='architectural 32 B transactions'))
def writes():
    d=Domain('writes',log=True);ck=d.ck;wr=d.times['nWR'];out=[];events=[]
    def test(name,records,reason):
        events.extend(dict(case=name,**x) for x in records)
        out.append(dict(case=name,status='PASS',source='read_after_write_validation.json',check=reason,
           requests=len(records),first_generated_ps=min(x['generated_ps'] for x in records),last_visible_ps=max(x['visible_ps'] for x in records)))
    a=d.base[0];uid=lib.submit(0,a,1,0,0,32);assert uid>0
    t=(1+d.times['nRCDWR']+d.times['nCWL']+d.times['nBL'])*ck
    d.advance(t);assert not d.recv(uid) and lib.version(a)==0
    # Issued read must queue, explicit immediate consume is denied.
    rid=lib.submit(0,a,0,t,1,32);assert rid>0
    d.advance(t+wr*ck-1)
    assert not d.recv(rid) and not d.recv(uid) and lib.version(a)==0
    d.advance(t+wr*ck);w=d.recv(uid)
    assert w and w['end_ps']==t and lib.version(a)==1
    d.advance(d.now+100*ck);r=d.recv(rid)
    assert r['version']==1 and r['issue_ps']>=w['visible_ps']
    test('C01/C02',[w,r],'same line, early consumption denied before recovery, RAW version 1')
    pair=d.batch([(0,a+32,1,32),(0,a+64,0,32)])
    assert pair[1]['version']==0 and pair[1]['issue_ps']>=pair[0]['visible_ps']
    test('same_bank_other_address',pair,'independent version, serialized bank')
    many=d.batch([(0,a+(k<<24),1,32) for k in range(1,5)])
    assert len({x['accepted_ps'] for x in many})==1
    test('multi_write',many,'four outstanding writes')
    p=d.base[1]
    local=d.batch([(1,p,1,32),(1,p,0,32)])
    assert local[1]['version']==1 and local[1]['issue_ps']>=local[0]['visible_ps']
    test('B04',local,'local write recovery and read')
    due=d.times['nREFI']*ck
    d.advance(due-4*ck)
    q=d.single(0,0,True)
    assert q['issue_ps']<due<q['visible_ps']
    y=d.single(0)
    assert y['version']==2
    s=d.drain()
    log=getcsv(d.log)
    refs=[x for x in log if x['action']=='REFab']
    assert len(refs)==32 and Counter(x['channel'] for x in refs)==Counter({str(i):2 for i in range(16)})
    assert min(int(e['time_ps']) for e in refs if e['channel']=='0')>=q['visible_ps']
    assert y['issue_ps']>=max(int(e['time_ps']) for e in refs if e['channel']=='0')+d.times['nRFC']*ck
    test('C06',[q,y],'drain before REFab, version survived refresh')
    assert all(x['visible_ps']==x['end_ps']+(wr*ck if x['wr'] else 0) for x in events)
    dump('read_after_write_validation.json',dict(status='PASS',records=events,stats=s,refs=refs,early_consume_rejected=True,versions='simulation only'))
    table('write_visibility_tests.csv',out)
if __name__=='__main__':contention();writes()
