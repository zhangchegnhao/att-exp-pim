"""Independent scope checks for lane count, copy-on-write migration and head partition."""
from dataclasses import fields
from att_dram.mapping.decode import migrate
from att_dram.microarchitecture.model import HW, Mode
from att_dram.microarchitecture.simulator import measure
from experiments.common import write_csv,write_json
from .execution import *
import csv

def lanes(d):
    source=BASE/'results'/config()['previous'][1]/'raw/mac_lane_sensitivity.csv'
    out=[]
    with source.open() as f:
        for x in csv.DictReader(f):
            if x['variant']!='fixed_interface' or x['mode'] not in ('F1','T4'):continue
            h=HW(**{k.name: (x[k.name]=='True' if k.type==bool else int(x[k.name])) for k in fields(HW)})
            r=measure(h,Mode(x['pu'],int(x['reuse'])),int(x['g']),int(x['length']))
            assert all(r[k]==int(x[k]) for k in ('total_cycles','qk_cycles','pv_cycles','macs','transferred_kv_bytes'))
            out.append(dict(x,source=str(source.relative_to(BASE)),boundary='01 PU QK + PV',replayed=True))
    assert {'8','16','32'}<={r['lanes'] for r in out}
    write_csv(d/'raw/mac_lane_sensitivity.csv',out)

def copy_test(d):
    rows=[]
    for action in ['pinned','new_pages','partial','full']:
        w=W(8,1,128)
        h=hardware()
        a=Device(w,h)
        old=a.AllocateKVCache(fixed(w,h,1,8))
        new=fixed(w,h,4,8)
        moved=0
        if action=='new_pages':a.plan=deploy(w,new,h,old,True)
        if action in ('partial','full'):
            a.plan,a.now,moved=migrate(w,old,new,a.d,h,0,action=='partial')
        migration=a.now
        assert a.d.stats['read_bytes']==a.d.stats['write_bytes']==moved
        plans=[asdict(old),asdict(a.plan)]
        for i in range(4):
            a.AppendKV()
            a.ExecuteAttention()
            drain=a.ReleaseContext(i==3)
        assert migration+drain+sum(s['step_cycles'] for s in a.steps)==a.now
        write_json(d/f'workloads/migration_{action}.json',dict(plans=plans+[asdict(a.plan)],steps=a.steps))
        rows.append(dict(action=action,generated=4,moved_B=moved,migration=migration,drain=drain,cycles=a.now,
          per_token=a.now/4,**{k:a.d.stats[k] for k in ('RD','WR','PRE','ACT','REFab','read_bytes','write_bytes')}))
    write_csv(d/'raw/migration.csv',rows)

def cluster(d):
    rows=[]
    for L in [128,1024,4096]:
        for n in (1,2,4,8):
            h=hardware()
            w=W(32//n,8//n,L)
            # Independent, identical partitions. Fixed 4-bank striping per group.
            p=choose(w,h,n=4)
            z=execute(w,p,h)[0]
            assert z['macs']*n==2*32*128*L
            for bw in [8,16,32]:
                inject=collect=0
                for part in range(n):
                    inject+=ceil(z['meta_B'],bw)+ceil(z['query_input_B'],bw)
                    start=inject+z['descriptor_cycles']
                    end=start+z['cycles']
                    collect=max(collect,end)+ceil(z['output_physical'],bw)
                    rows.append(dict(length=L,pch_count=n,part=part,bw=bw,first_head=part*w.hq,last_head=(part+1)*w.hq-1,
                        shared_input_end=inject,descriptor_B=z['meta_B'],query_B=z['query_input_B'],output_B=z['output_physical'],
                        local_start=start,local_end=end,local_cycles=z['cycles'],egress_end=collect,
                        local_read=z['read_bytes'],local_macs=z['macs'],scope='C logical head partition',evidence='D'))
    write_csv(d/'raw/head_partition_events.csv',rows)
    agg=[r for r in rows if r['part']+1==r['pch_count']]
    for r in agg:
        base=next(x for x in agg if x['length']==r['length'] and x['bw']==r['bw'] and x['pch_count']==1)
        r['speedup']=base['egress_end']/r['egress_end']
        r['efficiency']=r['speedup']/r['pch_count']
    write_csv(d/'raw/multi_pch.csv',agg)

def controls(d):
    rows=[]
    for L in (128,1024,4096,16384):
        w=W(32,4,L)
        a=InitializeAttDRAM(w)
        p=a.AllocateKVCache()
        start=perf_counter_ns()
        for i in range(10000):assert a.SelectMapping() is p
        elapsed=perf_counter_ns()-start
        rows.append(dict(length=L,placement_ns=a.placement_ns,lookup_ns=elapsed/10000,repeats=10000,
            table_host_B=len(profiles()[1]['static'])*a.h['host_entry_B'],extended_host_B=12*a.h['host_entry_B'],
            meta_B=a.descriptors,control_Bpc=a.h['control_Bpc'],cold_control=ceil(a.descriptors,a.h['control_Bpc'])))
    write_csv(d/'raw/control_overhead.csv',rows)
def extra(d):
    lanes(d)
    copy_test(d)
    cluster(d)
    controls(d)
