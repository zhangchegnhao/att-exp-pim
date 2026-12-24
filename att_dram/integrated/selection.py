from .tables import *
from .final import InitializeAttDRAM as selected
from .campaign import continuous
from .execution import execute
from pathlib import Path

def candidate(d,s,f,m,dyn):
    x=deepcopy(s['candidate'])
    tab=read(d/'calibration/static.json')
    table={k:{i:v[i] for i in ('n','bg')} for k,v in tab.items() if k.startswith('8-')}
    assert len(table)==12
    x.update(experiment='ATT-EXP-06',evidence='ready_for_review, simulation only, D proxies',
        hardware=hardware(),policy=dict(default='Extended-M6',entries=table,
        scope='Hq32 d128 B1 D R0 S0 16 B/cycle 16 banks T8',
        training=[96,384],cutoff_inclusive=256,fallback='M3 capacity checked then bounded 05 fallback',
        host_table_B=768,entrypoint='att_dram.integrated.final.InitializeAttDRAM',
        residency='pin placement and temporal mode, append descriptors only',
        guard='multi-stream R0 with G>mode gates each head until all bank states ready',
        scheduling='05 deployment order within admitted waves, one stream by default'),
        mapping_tables=dict(host='policy.entries',controller_bytes=131072,control_Bpc=16),
        capacity=dict(model='B',simulated_B_per_bank=16777216,simulated_B_per_PCH=268435456,die=None),
        resources=resources(hardware())[0],provenance=dict(inherited=s['study']['inherit'],
            calibration='calibration/static.json',sensitivity='hardware/parameters.json',study='config_snapshot.yaml'),
        support=dict(validation='raw/functional_regression.csv',admission='raw/multistream_throughput.csv',
             mapping='raw/selected_replay.csv',review='raw/architecture_selection.csv'),
        assumptions=['500 MHz event clock','one rank, one PCH','FP16 input/weights and FP32 state/output',
            'resident table and KV','no physical timing, area, energy, die topology or end-to-end TPOT'])
    (d/'final_att_dram.yaml').write_text(yaml.safe_dump(x,sort_keys=False))
    inputs=read(d/'workloads/inputs.json')
    from .validation import Numeric
    import torch
    torch.manual_seed(s['study']['seed'])
    torch.set_num_threads(1)
    checked=[]
    check=[]
    for r in m[m.method=='B1'].itertuples():
        w,p,h=restore(inputs[r.id])
        a=selected(w,d,h)
        assert a.AllocateKVCache()==p
        start=perf_counter_ns()
        for _ in range(1000):assert a.SelectMapping() is a.plan
        query=(perf_counter_ns()-start)/1000
        replay=r.length==128 or (r.G==8 and r.length==1024)
        if replay:
            test=Numeric(w) if r.length==128 else None
            a.ExecuteAttention(test)
            if test:checked.extend(test.rows)
            out=a.ExportPerformanceResult()
            a.ReleaseContext()
            assert out['metrics']['cycles']==r.cycles
            write_json(d/f'workloads/api_G{r.G}_{r.length}.json',out)
        check.append(dict(case_id=r.case_id,shape=r.shape,length=r.length,strategy=a.strategy,
            placement_ns=a.placement_ns,lookup_ns=query,matched_plan=True,replayed=replay,cycles=r.cycles,tag=r.tag))
    save(d,'selected_replay',check)
    save(d,'selected_numeric',checked)
    # End-to-end lifecycle tests of the selected mapping with the public API.
    new=[]
    for L,count in [(128,16),(1024,16),(4096,1),(16384,1)]:
        w=W(32,4,L)
        dev=selected(w,d,model_id='Qwen3-30B-A3B')
        p=dev.SelectMapping()
        for i in range(count):
            dev.AppendKV()
            z=dev.ExecuteAttention()
            dev.ReleaseContext(i==count-1)
        out=dev.ExportPerformanceResult()
        assert out['elapsed_lifecycle']==out['drain']+sum(t['step_cycles'] for t in dev.steps)
        write_json(d/f'workloads/selected_B_{L}.json',dict(steps=dev.steps,result=out))
        new.append(dict(initial=L,generated=count,cycles=dev.now,per_step=dev.now/count,drain=out['drain'],
            **p.info(),**out['cumulative_commands']))
    save(d,'selected_decode',new)
    # Capacity fallback and uneven placement checks.
    cases=[]
    for w,h in [(W(32,4,256),dict(capacity=32768)),(W(32,4,128,batch=4,lengths=(32,96,64,128)),
           dict(uneven=[16384 if b%3==0 else 1048576 for b in range(16)]))]:
        a=selected(w,d,h)
        p=a.AllocateKVCache()
        res=a.ExecuteAttention()
        a.ReleaseContext()
        counts=Counter(b for _,_,_,b,_ in p.extents)
        for b in range(16):
            cases.append(dict(batch=w.batch,strategy=a.strategy,cycles=res['cycles'],waves=res['waves'],bank=b,
                capacity=h['uneven'][b] if 'uneven' in h else h['capacity'],allocated=counts[b]*128*w.dim,
                groups=len({(r,j) for r,j,k,t,x in p.extents if t==b})))
    save(d,'selected_capacity_fallback',cases)
    base=m[(m.method=='B1')&(m.tag=='base')].copy()
    base['implementation']='Extended-M6'
    base['speedup_P0_over_selected']=base.pop('speedup')
    base['cycle_reduction_P0_over_selected']=base.pop('cycle_reduction')
    base['speedup_vs_B1']=1.
    base['speedup_vs_P0']=base.vs_P0
    save(d,'selected_profiles',base)
    cols='case_id implementation shape length workload hw_id cycles local_only tail increment query_input_B output_physical macs useful read_bytes state_physical command_rate bandwidth allocated_B hw_storage_B energy_proxy area_proxy'.split()
    base[cols].to_csv(d/'att_dram_performance_profiles.csv',index=False)
    key=base.hw_id.unique().item()
    for src,dest in [('hardware_resource_ledger','resource_ledger'),('dram_capacity_model','capacity_profile'),('energy_breakdown','energy_profile')]:
        z=pd.read_csv(d/'raw'/(src+'.csv'))
        z=z[z.hw_id==key]
        if src=='energy_breakdown':z=z[z.case_id.isin(base.case_id)]
        if src=='dram_capacity_model':z=z[z.method=='B1']
        assert len(z)
        z.to_csv(d/('att_dram_'+dest+'.csv'),index=False)

def decisions(d):
    rows=[
      ('PU lanes','16 FP16 per Bank','01 replay + supply sweep','mac_lane_sensitivity'),
      ('Temporal modes','T1 / T2 / T4 / T8','G ≥ 8 gains, T4 costs less','t4_t8_comparison'),
      ('KV layout','D, one 4 KiB VTB','E wins in hot streams','kv_layout_comparison'),
      ('Block context','One per Bank','P3 gains vary by shape','architecture_ablation'),
      ('Local merge','2 FP32 FMA, shared issue','Limits block state traffic','reduction_comparison'),
      ('Softmax','2 EXP, Q4, MAX/SUM 4, 128 bit','Early shared gamma, small deltas','softmax_srnu_sensitivity'),
      ('Reduction','Streaming R0','R3 helps high fan-in','reduction_comparison'),
      ('SRNU','4 FMA, 4 slots, FIFO 4, 256 bit','Reciprocal + 4 multipliers','softmax_srnu_sensitivity'),
      ('Placement','Extended-M6 + M3 fallback','Independent 96 / 384 training','mapping_generalization'),
      ('Capacity','16 MiB / Bank, 256 MiB / PCH','Simulation B only, no die claim','dram_capacity_model'),
      ('Resources','474,016 B logical, 500 MHz','D proxies, no physical sign-off','hardware_resource_ledger')]
    save(d,'architecture_selection',[dict(item=i,choice=c,support=k,source=v+'.csv',status='ready_for_review') for i,c,k,v in rows])
