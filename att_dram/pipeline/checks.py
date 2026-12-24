"""Gate all sweeps on archived models, actual event orders, and external IDRAM."""
from collections import Counter,defaultdict
from dataclasses import replace
from itertools import product
import math,json,csv
from experiments.common import write_csv
from att_dram.experiments.audit import sha
from att_dram.memory.checks import baseline,replay
from att_dram.memory.settings import BASE
from .acg import ACG
from .resources import ledger


def numerical(s,orders):
    import torch
    from att_dram.functional.config import Config
    from att_dram.functional.kv_layout import KVCache
    from att_dram.functional.reference import reference
    from att_dram.functional.smu import merge,fold,State,empty
    from att_dram.functional.srnu import normalize
    from att_dram.functional.pu import Counts,make_pu
    from att_dram.functional.softmax import bg_softmax
    from att_dram.experiments.metrics import metrics
    torch.set_num_threads(1)
    old=json.loads((BASE/'results'/s['previous'][0]/'manifest.json').read_text())['configuration']
    torch.manual_seed(s['matrix']['seed'])
    for g in (1,2,4,8,16):
        active=min(g,4)
        q=torch.randn(1,g,128).half()
        key,val=torch.randn(2,1,1,257,128).half()
        for w in ('fp16','fp32'):
            c=replace(Config(**old['hardware']),pu='temporal',heads=g,kv_heads=1,weight=w,
                      max_active=active,spatial_modes=((16,1),))
            for kind in ('normal','masked','empty','extreme','tied'):
                cache=KVCache(c,1)
                valid=torch.ones(1,257,dtype=torch.bool)
                if kind=='masked':
                    valid[:,::3]=False
                    valid[:,32:64]=False
                if kind=='empty':
                    valid.zero_()
                k=key*256 if kind=='extreme' else key*0 if kind=='tied' else key
                start=0
                for n in ((1,15,16,17,31,32,33,127,128,129,257) if kind=='normal' else (257,)):
                    cache.append(k[:,:,start:n],val[:,:,start:n],valid[:,start:n])
                    start=n
                    ref=reference(q,k[:,:,:n],val[:,:,:n],valid[:,:n])
                    blocks=[buf for _,buf in cache.blocks(0)]
                    kk,vv,mask=[torch.stack(data,1) for data in
                        ([x.key for x in blocks],[x.read_value() for x in blocks],[x.valid for x in blocks])]
                    unit=make_pu(c,Counts())
                    states={}
                    for base in range(0,g,active):
                        x=unit.qk(q[:,base:base+active],kk,mask)/math.sqrt(c.dim)
                        m,l,weight=bg_softmax(x,mask,c)
                        if kind=='extreme':
                            assert (weight==0).any()
                        if kind=='empty':
                            assert (l==0).all() and torch.isneginf(m).all()
                        y=unit.pv(weight,vv,mask)
                        for z in range(active):
                            states[base+z]=State(0,(base+z,),m[:,:,z:z+1],l[:,:,z:z+1],y[:,:,z:z+1])
                    for strategy in ('ordinary','gamma'):
                        out=[]
                        for head,st in states.items():
                            banks={}
                            indices=orders[strategy,head] if g==4 and n==257 else range(len(blocks))
                            for i in indices:
                                b=i%4
                                state=st.select(i)
                                if b in banks:
                                    state=merge(banks[b],state,2,strategy=='gamma')
                                banks[b]=state
                            final=fold(list(banks.values()),2,strategy=='gamma')
                            assert torch.equal(merge(empty(1,c.dim,0,(head,)),final,2).o,final.o)
                            out.append(normalize(final))
                        result=metrics(torch.cat(out,1),ref,old['tolerances'],w)
                        assert result['passed'],(kind,g,n,w,result)
                        yield dict(group=g,attention='MHA' if g==1 else 'GQA' if g<=8 else 'MQA',
                            strategy=strategy,weight=w,distribution=kind,length=n,
                            event_replay=g==4 and n==257,**result)


def validate(sim,r,exe,tmp):
    events=sorted(sim.logbook,key=lambda e:e['cycle'])
    ids=defaultdict(Counter)
    versions=Counter()
    stages=defaultdict(list)
    pages={}
    started={}
    last={}
    for e in events:
        b,t,op=e['bank'],e['cycle'],e['event']
        key=(e['step'],b,e['request'],e['batch'],e['block'])
        head=(e['step'],b,e['request'],e['head'])
        ids[key][op]+=1
        if op in ('QK','PV'):
            stages['pu',b].append((t,t+e['duration']))
        if op=='SMU_START':
            stages['smu',b].append((t,t+e['duration']))
            assert last[key,e['head']]<=t and e['version']==versions[head]
        if op=='OUTPUT_READY':
            last[key,e['head']]=t
        if op=='SMU_COMPLETE':
            versions[head]+=1
            assert versions[head]==e['version']
        if op=='FMA':
            assert e['duration']*sim.c.fma>=e['ops']==129
        if op=='BUFFER':
            pk=b,e['context'],e['page']
            if e['state']=='ALLOCATED':
                assert pk not in pages
                pages[pk]=key
            if e['state']=='FREE':
                assert pages.pop(pk)==key
        if op=='GATHER_FILL':
            assert (b,e['page']) not in started
            started[b,e['page']]=key
        if op=='GATHER_RELEASE':
            assert started.pop((b,e['page']))==key
        if op in ('EXP','GAMMA_EXP'):
            stages['exp',0].append((t,t+e['duration']))
        if 'channel' in e:
            stages['wire',e['channel']].append((t,t+e['duration']))
    assert not started and not pages
    for data in stages.values():
        assert all(x[1]<=y[0] for x,y in zip(data,data[1:]))
    for key,x in ids.items():
        assert x['QK']==x['PV']==x['CONTEXT_RELEASE']==1
        assert x['SOFTMAX_REQUEST']==x['WEIGHT_READY']==x['SMU_COMPLETE']
    assert len(ids)==r['work']
    d=sim.d
    assert d.peak<=d.limit
    latest=Counter()
    for e in d.trace:
        if e['op'] in ('RD','WR'):
            link=e['bank'] if d.private else 0
            assert latest[link]<=e['start_ps']
            latest[link]=e['end_ps']
    return replay(exe,tmp,d.trace)


def gates(s,exe,tmp,dest):
    raw,tr=dest/'raw',dest/'traces'
    rows=[]
    def ok(name,**z):
        rows.append(dict(check=name,passed=True,**z))
    for name in s['previous']:
        p=BASE/'results'/name
        m=json.loads((p/'manifest.json').read_text())
        assert m['passed']
        assert all(sha(p/k)==v for k,v in m['output_sha256'].items())
        assert all(sha(BASE.parent/k)==v for k,v in m['source_sha256'].items())
        ok(name,outputs=len(m['output_sha256']))
    old=json.loads((BASE/'results'/s['previous'][2]/'resolved_config.json').read_text())
    for row in baseline(old):
        ok('01 '+row['mode'],**{k:v for k,v in row.items() if k!='passed'})
    for layout,expected in [('D',1472),('E',1359)]:
        model=ACG(s,dict(length=32,layout=layout,disable_bg=True))
        r=model.run()
        assert r['qk']==1349 and r['pv']==expected and r['RD']==512
        assert ledger(s,model.c)['logical_context']==8800
        ok('02 '+layout,qk_cycles=r['qk'],pv_cycles=r['pv'],total_cycles=r['qk']+r['pv'])
    sim=ACG(s,dict(length=256,group=1,active=1,ideal=True,schedule='fixed'),True)
    r=sim.run()
    for b in sim.banks:
        assert b.pu_ranges==[(0,256),(256,512),(512,768),(768,1024)]
    assert r['initializations']==r['merges']==4 and r['acg']>1024
    ok('ideal',pu_path=1024,total_cycles=r['acg'])
    write_csv(tr/'ideal.csv',sim.logbook)
    orders={}
    for tag,opts in [('A',dict(arch='A',contexts=1)),('B',dict(arch='B')),('D',{}),
         ('prefetch',dict(fetch='early',arrival='stream',gamma='early',scope='bank',queue=1)),
         ('vtb',dict(layout='D',length=15,decode=2,gamma='shared')),
         ('spill',dict(layout='D',length=15,decode=3,streams=2)),
         ('single_port',dict(gather_ports=1,pages=1,output_ports=1,gamma='shared',arrival='block'))]:
        opts={'length':257,**opts}
        sim=ACG(s,opts,True,True)
        r=sim.run()
        count=validate(sim,r,exe,tmp)
        ok('ACG '+tag,total_cycles=r['acg'],commands=count,init=r['initializations'],
           merges=r['merges'],macs=r['macs'],queued=r['queue_peak'],peak=r['peak_context'])
        events=sorted(sim.logbook,key=lambda x:x['cycle'])
        if tag in ('A','D'):
            for h in range(4):
                order=[x['block'] for x in events if x['event']=='SMU_COMPLETE' and x['head']==h]
                assert sorted(order)==list(range(9))
                orders['ordinary' if tag=='A' else 'gamma',h]=order
        if tag in ('A','B','D'):
            write_csv(tr/('timeline_'+tag+'.csv'),[x for x in events if 'ISSUE' not in x['event'] and x['event']!='WORD_READY'])
        if tag=='D':
            write_csv(tr/'acg_cycle.csv',events)
            for file,ops in [('bank_pu','QK PV QK_ISSUE PV_ISSUE WORD_READY OUTPUT_READY'),
                    ('softmax_queue','SOFTMAX_REQUEST QUEUE_IN QUEUE_OUT SOFTMAX_START SOFTMAX_COMPLETE WEIGHT_READY'),
                    ('smu_merge','GAMMA_REQUEST GAMMA_READY INITIALIZE FMA SMU_START SMU_COMPLETE STATE_WRITEBACK RUNNING_READY'),
                    ('buffer_lifecycle','BUFFER CONTEXT_RELEASE GATHER_FILL GATHER_READ GATHER_READY GATHER_RELEASE')]:
                write_csv(tr/(file+'.csv'),[x for x in events if x['event'] in ops.split()])
            write_csv(tr/'dram_commands.csv',sim.d.trace)
        if tag=='spill':
            assert r['vtb_spills'] and r['vtb_reloads']
            write_csv(tr/'spill_commands.csv',sim.d.trace)
        if tag=='vtb':
            write_csv(tr/'append_commands.csv',sim.d.trace)
            write_csv(tr/'append_steps.csv',sim.steps)
    values=list(numerical(s,orders))
    write_csv(raw/'functional_regression.csv',values)
    ok('00 FP64',outputs=len(values),error=max(x['max_abs'] for x in values))
    write_csv(raw/'calibration.csv',rows)
    print('Calibration passed',len(values),'numerical cases',sum(x.get('commands',0) for x in rows),'IDRAM commands',flush=True)
