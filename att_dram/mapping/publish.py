"""Derive comparisons after all measured choices and oracle candidates are immutable."""
import json
from dataclasses import asdict,fields
import pandas as pd
import numpy as np
import yaml
from experiments.common import write_csv
from .api import SelectMapping,ExecuteMapping,AttentionWorkload


def accuracy(z,s,save):
    summary=[]
    ranks=[]
    v=s['matrix']
    z=z.copy()
    z['relative_error']=(z.predicted/z.cycles-1).abs()
    z['error']=z.predicted-z.cycles
    for (split,key),group in z.groupby(['split','cohort']):
        ordered=group.sort_values('predicted',kind='stable')
        top=ordered.head(v['topk'])
        near=top[top.predicted<=top.predicted.min()*(1+v['confidence'])]
        chosen=near.sort_values(['estimate_state_est','estimate_predicted_bytes','predicted'],kind='stable').iloc[0]
        best=group.loc[group.cycles.idxmin()]
        def regret(x):return x.cycles/best.cycles-1
        ranks.append(dict(split=split,cohort=key,candidates=len(group),topk_hit=int(top.cycles.min()==best.cycles),
           selected_id=chosen.id,oracle_id=best.id,selected=chosen.cycles,oracle=best.cycles,regret=regret(chosen),
           first_regret=regret(ordered.iloc[0]),rank_corr=group.cycles.rank().corr(group.predicted.rank())))
    ranking=pd.DataFrame(ranks)
    for split,part in z.groupby('split'):
        rk=ranking[ranking.split==split]
        summary.append(dict(split=split,n=len(part),cohorts=len(rk),MAE=part.error.abs().mean(),
             RMSE=np.sqrt(part.error.pow(2).mean()),MAPE=part.relative_error.mean(),
             P95=part.relative_error.quantile(.95),spearman=rk.rank_corr.mean(),
             top3=rk.topk_hit.mean(),regret=rk.regret.mean(),first_regret=rk.first_regret.mean(),
             worst=rk.regret.max()))
    sets={k:set(x.length) for k,x in z.groupby('split')}
    assert sum(len(x) for x in sets.values())==len(set.union(*sets.values()))
    save('cost_model_accuracy',z)
    save('prediction_summary',pd.DataFrame(summary))
    save('ranking',ranking)
    save('data_split',z[['id','split','cohort','G','length','supply','link']])


def derive(s,d):
    def read(k):return pd.read_csv(d/'raw'/(k+'.csv'))
    def save(k,z):
        assert not z.empty,k
        z.to_csv(d/'raw'/(k+'.csv'),index=False)
    accuracy(read('accuracy'),s,save)
    main=read('main')
    main['label']=np.where(main.attention=='GQA','GQA-'+main.G.astype(str),main.attention)
    rows=[]
    for (L,kv),group in main.groupby(['length','hkv']):
        assert len(group)==9
        for f in ['physical_bank','hw_storage_B','macs','allocated_B','banks','link','design','max_heads','capacity','supply','layout']:
            assert group[f].nunique()==1,f
        m=group.set_index('method')
        best=m.loc[m.cycles.idxmin()]
        prop=m.loc['Proposed']
        strong=m.loc['M6']
        main.loc[group.index,'speedup_m6']=strong.cycles/group.cycles
        rows.append(dict(length=L,G=prop.G,attention=prop.label,id=prop.id,selected_n=prop.n,
            selected_bg=prop.bg,mode=prop['mode'],m6_n=strong.n,m6_bg=strong.bg,cycles=prop.cycles,M6=strong.cycles,
            speedup=strong.cycles/prop.cycles,with_control=strong.with_descriptor/prop.with_descriptor,
            best=best.name,best_cycles=best.cycles,best_n=best.n,best_bg=best.bg,best_mode=best['mode'],
            regret=prop.cycles/best.cycles-1))
    save('ssr_mapping_performance',main)
    save('mapping_baseline_comparison',main[main.method!='Proposed'])
    save('attention_type_comparison',pd.DataFrame(rows))
    copy=read('mapping_ablation')
    assert (copy.groupby(['length','hkv']).size()==8).all()
    for _,r in copy[copy.method=='A7'].iterrows():
        assert r.id in set(main[main.method=='Proposed'].id)
    tmp=read('bank_scaling')
    tmp=tmp[tmp.bg==(tmp.n+3)//4].copy()
    timing=read('timing_control')
    timing['supply']='S0-short'
    tmp=pd.concat([tmp,timing],ignore_index=True).sort_values(['supply','link','n'])
    tmp['speedup']=tmp.groupby(['supply','link']).cycles.transform('first')/tmp.cycles
    tmp['efficiency']=tmp.speedup/tmp.n
    tmp['gain']=1-tmp.cycles/tmp.groupby(['supply','link']).cycles.shift()
    save('scaling_efficiency',tmp)
    sat=[]
    for (top,bw),x in tmp.groupby(['supply','link']):
        y=x[x.cycles<=x.cycles.min()*(1+s['matrix']['saturation_threshold'])].iloc[0]
        sat.append(dict(supply=top,link=bw,N_sat=y.n,near=y.cycles,best=x.cycles.min(),
                   fastest_n=x.loc[x.cycles.idxmin(),'n'],id=y.id))
    save('saturation',pd.DataFrame(sat))
    t=read('context_policy')
    save('temporal_mode_selection',t)
    sweep=read('supply_sensitivity')
    best=sweep.loc[sweep.groupby(['supply','link']).cycles.idxmin()]
    save('supply_choices',best)
    save('architecture_selection',pd.concat([x.assign(source=name) for name,x in
        [('layer',main[main.method=='Proposed']),('sharing',read('sharing_policy')),
         ('context',t),('capacity',read('kv_capacity')),('supply',read('adaptive_supply'))]],ignore_index=True))
    budget=read('hardware_resource_count')
    result=[]
    for key,a in [('joint',read('joint_hardware')),('context',read('context_capacity_sensitivity').query('G==8'))]:
        joined=a.merge(budget[['id','proxy0','proxy2']],on='id')
        for j in range(3):
            price='proxy'+str(j)
            for _,r in joined.iterrows():
                dominant=joined[(joined[price]<=r[price])&(joined.cycles<=r.cycles)&
                          ((joined[price]<r[price])|(joined.cycles<r.cycles))]
                result.append(dict(id=r.id,case=key,design=r.design,layout=r.layout,mode=r['mode'],
                    max_heads=r.max_heads,dual=r.dual_layout,price=j,proxy=r[price],cycles=r.cycles,pareto=dominant.empty))
    save('area_sensitivity',pd.DataFrame(result))
    r=read('performance')
    for _,x in r.iterrows():
        assert x.macs==x.useful_macs and x.state_count==x.heads+x.bg_merges+x.pch_merges
        assert x.state_payload==x.state_packets*(x.dim+2)*4
        assert x.state_physical==x.state_payload+x.padding+x.header_bytes
        assert x.cycles==x.local_only+x.increment==x.T_last_local_state+x['tail']
    save('pareto',pd.DataFrame(result).query('price==1'))
    # Keep measured ranking separate from the policy trained on L=96.
    top=pd.concat([read('topology_main'),main.query('length==128 and G in [1,4,8,32] and method in ["M3","M6","Proposed"]')])
    top=top.sort_values(['cycles','n','bg']).reset_index(drop=True)
    top=top.loc[top.groupby(['G','supply']).cycles.idxmin()]
    caps=read('kv_capacity').copy()
    caps['budget_KiB']=(caps.capacity//1024).astype(str)
    default=main[main.method=='M6']
    save('decision_policy',pd.concat([default.assign(source='main'),top.assign(source='topology'),
                 caps.assign(source='capacity')],ignore_index=True))
    for name,df in [('main',main),('ablation',copy)]:
        base=df[df.method==('M6' if name=='main' else 'A0')].set_index(['length','G'])
        out=[]
        for method,a in df.groupby('method'):
            x=a.set_index(['length','G']).sort_index()
            ratio=base.cycles/x.cycles
            out.append(dict(method=method,speedup=np.exp(np.log(ratio).mean()),wins=(ratio>1).sum(),
                       ties=(ratio==1).sum(),losses=(ratio<1).sum(),worst=ratio.min(),best=ratio.max(),
                       read_B=x.read_bytes.sum(),state_B=x.state_physical.sum(),mean_n=x.n.mean(),
                       peak_mean=x.imbalance.mean(),descriptor_speedup=np.exp(np.log(base.with_descriptor/x.with_descriptor).mean())))
        save(name+'_summary',pd.DataFrame(out))
    z=read('multistream_mapping')
    out=[]
    for (case,b),x in z.groupby(['scenario','batch']):
        for _,row in x.iterrows():
            dominant=x[(x.throughput>=row.throughput)&(x.mean_latency<=row.mean_latency)&(x.fairness>=row.fairness)&
                ((x.throughput>row.throughput)|(x.mean_latency<row.mean_latency)|(x.fairness>row.fairness))]
            out.append(dict(id=row.id,batch=b,scenario=case,method=row.method,throughput=row.throughput,
                latency=row.mean_latency,fairness=row.fairness,wait=row.max_wait,pareto=dominant.empty))
    save('stream_pareto',pd.DataFrame(out))
    req=read('request_completion')
    save('request_slowdown',z[['id','method','scenario','batch']].merge(req.dropna(subset=['slowdown']),on='id'))
    migration=read('migration_cost')
    movement=[]
    for _,x in migration.iterrows():
        trace=pd.read_csv(d/'traces'/('movement_'+x.action+'.csv'))
        for phase,op in [('migration_read','RD'),('migration_write','WR')]:
            events=trace[(trace.phase==phase)&(trace.op==op)]
            assert len(events)*32==x.moved
            for bank,grp in events.groupby('bank'):
                movement.append(dict(id=x.id,action=x.action,bank=bank,op=op,bytes=len(grp)*32,
                    transfer_window_ps=grp.end_ps.max()-grp.start_ps.min(),
                    Bpc_over_blocked_interval=len(grp)*32/x.migration,blocked_cycles=x.migration,
                    metadata_updates=int(len(grp)*32//16384) if op=='WR' else 0,layout_conversion=0))
    save('migration_ports',pd.DataFrame(movement))
    host=[]
    for name in ['model.json','supply.csv','sharing.csv','reduction.csv']:
        host.append(dict(file=name,disk_bytes=(d/'cost_tables'/name).stat().st_size,location='host'))
    save('cost_storage',pd.DataFrame(host))
    return main


def verify_api(s,d,main):
    plans=json.loads((d/'mapping_plans/all.json').read_text())
    out=[]
    for _,r in main.query('method=="Proposed" and length==128').iterrows():
        x=plans[r.id]
        w=AttentionWorkload(**{f.name:x['workload'][f.name] for f in fields(AttentionWorkload)})
        args=(x['hardware'],d/'cost_tables/supply.csv',d/'cost_tables/model.json')
        plan=SelectMapping(w,{},None,*args)
        assert json.loads(json.dumps(asdict(plan)))==dict(x['plan'],overhead_ns=plan.overhead_ns)
        again=SelectMapping(w,{},plan,*args)
        assert again.extents==plan.extents
        result=ExecuteMapping(w,plan,x['hardware'])
        m=result['metrics']
        assert m['cycles']==r.cycles and m['state_physical']==r.state_physical and m['read_bytes']==r.read_bytes
        out.append(dict(id=r.id,passed=True,selected=plan.mode,ns=plan.overhead_ns,
                        runtime_ns=again.overhead_ns,cycles=r.cycles))
    write_csv(d/'raw/api_replay.csv',out)


def candidate(s,d):
    data=json.loads((d/'cost_tables/model.json').read_text())
    root=dict(s['hardware'],selector='M6')
    from .deployment import SelectMapping as select
    check=[]
    for _,r in pd.read_csv(d/'raw/main.csv').query('method=="M6"').iterrows():
        w=AttentionWorkload(r.hq,r.hkv,r.length)
        plan=select(w,{},None,root,d/'cost_tables/supply.csv',data)
        again=select(w,{},plan,root,None,data)
        assert again.extents==plan.extents
        result=ExecuteMapping(w,plan,root)
        z={**result['metrics'],**result['resources']}
        assert all(z[k]==r[k] for k in ['cycles','read_bytes','state_physical','meta_B','with_descriptor'])
        check.append(dict(id=r.id,passed=True,cycles=z['cycles'],new_ns=plan.overhead_ns,resident_ns=again.overhead_ns))
    write_csv(d/'raw/deployment_replay.csv',check)
    policy=dict(default='M6',static_by_Hkv=data['static'],
        scope='Hq=32, d=128, L=128/512, B=1, S0 16 B/cycle, 16 banks, D, R0, T8 hardware',
        entrypoint='att_dram.mapping.deployment',training_length=96,search='offline experiments only',
        deployment_checks='raw/deployment_replay.csv',scheduler='fifo single, rr staggered, pressure above PCH context count, otherwise balanced for mixed or interleaved',
        migration='disabled by default, quiescent copy only', admission='open PCH folds in head order per multi-KV request',
        fallback='capacity-checked M3 or bounded search if M3 is infeasible',
        runtime='pin old pages and temporal width, select admission-cohort schedule',
        initial='prefill',controller='host software, descriptor table at PCH',
        offline_profiles=['cost_tables/supply.csv','cost_tables/model.json'])
    spec=dict(experiment='ATT-EXP-05',evidence='candidate event model only',pu=dict(s['pu'],bw=32),
        memory=dict(s['memory'],banks=16,link=root['link'],gather=root['gather']),
        bank_acg={**s['pipeline'],**s['default'],'design':root['design'],'contexts':1,
                  'active':8,'group':8,'scope':'pch','participants':4},
        workload_overrides=['active = plan.mode','group = Hq / Hkv','participants = nonempty banks per KV group',
            'length, streams, layer and KV groups from workload','legacy ACG defaults are not physical placement'],
        multistream_variant=dict(stream_limit=32,mandatory='reserve running states and tags for all admitted streams'),
        mapping_tables=dict(host='cost_tables',controller_bytes=root['controller_budget_B'],control_Bpc=root['control_Bpc']),
        precision=dict(query='fp16',kv='fp16',weight='fp16',state='fp32',output='fp32'),
        alternative_designs=['E for repeated VTB contention','R3 for large shard count and constrained PCH','T4 for limited bank storage'],
        hardware=root,policy=policy,
        support=dict(functional='00 FP64 and 05 mapped tests',temporal='01 T1/T2/T4/T8 reuse',
            layout='02 D/E and 05 decode',issue='03 A, shared issue',reduction='04 streaming R0',
            deployment='05 measured fixed budget, no free remapping'),
        assumptions=['500 MHz','one rank, one pseudochannel','S1/S2 exploratory','metadata, controller and link budgets',
            'no measured power or physical area','no inter-PCH reduction or system TPOT'])
    (d/'final_att_dram_candidate.yaml').write_text(yaml.safe_dump(spec,sort_keys=False,allow_unicode=True))


def publish(s,d):
    from .plots import draw
    from .report import report
    from .supplement import paired,contention
    paired(s,d)
    contention(s,d)
    main=derive(s,d)
    verify_api(s,d,main)
    candidate(s,d)
    draw(s,d)
    report(s,d)
    from .audit import validate
    from experiments.common import write_json
    write_json(d/'conservation_audit.json',validate(d))
    for ext in ['svg','png','csv']:
        assert len(list((d/'figures').glob('*.'+ext)))==25
