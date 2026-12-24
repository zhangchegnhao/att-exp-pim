"""Derive tables exclusively from immutable inputs, counters and checkpoints."""
import json,csv,yaml
import numpy as np
import pandas as pd
from .execution import *
from .cost import resources,area,activity,proxy
from att_dram.experiments.audit import sha
from att_dram.mapping.campaign import uid
from experiments.common import write_json
from att_dram.mapping.policy import phase4

def read(f):return json.loads(f.read_text())

def restore(x):
    w=W(**{k:tuple(v) if isinstance(v,list) else v for k,v in x['w'].items()})
    p=MappingPlan(**{k:tuple(map(tuple,v)) if isinstance(v,list) else v for k,v in x['p'].items()})
    return w,p,x['h']

def save(d,key,data):
    f=pd.DataFrame(data)
    assert len(f),key
    f.to_csv(d/'raw'/(key+'.csv'),index=False)
    return f

def rows(d):
    roots=[d,d/'supplement']
    spec={k:v for root in roots for k,v in read(root/'workloads/inputs.json').items()}
    allcases,steps,sums,req,acts,energies=[],[],[],[],[],[]
    cache={}
    ledger=[]
    sensitivity=[]
    hardware_info={}
    def record(h,dim=128,reserve=0,lanes=16):
        key=uid([h,dim,reserve,lanes])
        if key not in cache:
            summary,items=resources(h,dim,lanes,reserve)
            info=dict(hw_id=key,dim=dim,lanes=lanes,**{k:v for k,v in h.items() if k!='uneven'})
            hardware_info[key]=dict(h=h,dim=dim,lanes=lanes,reserve=reserve)
            cache[key]=dict(info,**summary)
            ledger.extend(dict(hw_id=key,**r) for r in items)
            for weight in config()['study']['area_weights']:
                sensitivity.append(dict(hw_id=key,byte_cost=weight,evidence='D',**area(items,weight)))
        return cache[key]
    canonical={name:record(hardware(name)) for name in config()['study']['policies']}
    for n in (8,32,64):canonical['Lane'+str(n)]=record(hardware(),lanes=n)
    save(d,'hardware_summary',[dict(method=k,**v) for k,v in canonical.items()])
    for root,row in [(root,row) for root in roots for row in csv.DictReader((root/'raw/index.csv').open())]:
        x=spec[row['id']]
        w,p,h=restore(x)
        key=row['timing']
        data=read(root/'workloads/checkpoints'/(key+'.json'))
        assert x['timing']==key
        verify(w,p,h)
        cap=max(a+128*w.dim for _,_,_,b,a in p.extents)
        reserve=474016-resources(h,w.dim)[0]['hw_storage_B'] if row['tag']=='buffer' else 0
        assert reserve>=0
        r=record(h,w.dim,reserve)
        w1=(w.hq,w.hkv,w.dim)==(32,4,128) and max(w.sizes)+x['steps']<=40960
        base=dict({**row,**r,**p.info()},hq=w.hq,hkv=w.hkv,attention=w.kind,G=w.g,length=w.length,
            batch=w.batch,scope=w.scope,workload='W1' if w1 else 'W0',initial=w.length,generated=x['steps'],
            boundary='B' if x['steps'] else 'A',logical_B=w.logical,peak_page_end_B=cap,
            shape=w.kind if w.kind!='GQA' else 'GQA-'+str(w.g))
        ident={k:base[k] for k in ('axis','method','tag','hw_id','case_id','boundary','length','batch','G','workload','generated')}
        def power(a,step=0):
            common=dict(ident,step=step)
            acts.append(dict(common,**a))
            for weight in config()['study']['energy_weights']:
                e=proxy(a,weight)
                energies.append(dict(common,**e,per_request=e['energy_proxy']/w.batch,
                    power_proxy=e['energy_proxy']/a['background_cycles'],efficiency=w.batch/e['energy_proxy']))
            return proxy(a)['energy_proxy']
        if not x['steps']:
            z=data['metrics']
            assert z['RD']*32==z['read_bytes'] and z['macs']==w.macs and z['cycles']==z['T_final_output']
            assert z['increment']==z['local_shift']+z['tail']
            assert z['tail']==z['T_final_output']-z['T_last_local_state']
            assert z['logical_reads']==w.logical*ceil(w.g,p.mode)
            e=power(activity(z,w,h))
            allcases.append(dict(base,**z,energy_proxy=e,T_coupled=z['cycles'],eff_area=z['throughput']/r['area_proxy'],
                output_heads_pc=z['heads']/z['cycles'],per_bank_bw=z['bandwidth']/z['active_banks'],
                head_gate=bool(w.batch>1 and h['stream_limit']>1 and w.g>p.mode and h['design']=='R0' and not h['central']),context_stalls=z['pcontext_wait'],running_deferred=z['context_deferred'],spills=0,reloads=0,
                command_util=z['command_rate']*769/2000,eff_energy=w.batch/e,edp=e*z['cycles']))
            if row['axis'] in ('multi','arrival','w1_fixed'):
                req.extend(dict(ident,**{k:v for k,v in item.items() if k!='length'},tokens=item['length']) for item in data['requests'])
        else:
            u=data['summary']
            seq=data['steps']
            assert sum(t['step_cycles'] for t in seq)+u['drain']==u['total']
            assert len(seq)==x['steps']
            total=0
            for i,z in enumerate(seq,1):
                assert z['length']==w.length+i and z['step_cycles']==z['cycles']+z['append']
                a=activity(z,replace(w,length=w.length+i),h)
                if i==len(seq):
                    a['background_cycles']+=u['drain']
                    for k in ('RD','WR','ACT','PRE','REFab'):
                        diff=u[k]-sum(t['step_'+k] for t in seq)
                        assert diff>=0
                        a[k]+=diff
                        a['command_events']+=diff
                    a['array_bits']=256*(a['RD']+a['WR'])
                    for k in ('vtb_read','vtb_write'):
                        a[k]+=u[k+'_bytes']-sum(t[k+'_bytes'] for t in seq)
                en=power(a,i)
                total+=en
                steps.append(dict({**base,**z},drain=u['drain'] if i==len(seq) else 0,
                    energy_including_drain=en,descriptor_cycles=ceil(z['update_B'],h['control_Bpc']),
                    step_logical_B=w.logical//w.length*z['length'],new_pages=(z['update_B']-w.batch*h['schedule_B'])//h['extent_B']))
            add=lambda k:sum(t[k] for t in seq)
            sums.append(dict(base,**u,append=add('append'),attention=add('cycles'),tail=add('tail'),
                  increment=add('increment'),output=add('output_busy'),query_B=add('query_B'),gather_read=add('gather_read'),
                  gather_write=add('gather_write'),bypass=add('vtb_bypass'),update_B=add('update_B'),control_ns=add('control_ns'),
                  final_allocated_B=seq[-1]['allocated_B'],per_step=u['total']/len(seq),per_token=u['total']/len(seq)/w.batch,
                  energy_proxy=total,energy_per_step=total/len(seq),edp=total*u['total'],host_step_ns=add('control_ns')/len(seq)))
    write_json(d/'hardware/catalog.json',hardware_info)
    write_json(d/'hardware/parameters.json',dict(area={k:v for k,v in phase4()['matrix'].items() if k.startswith('area')},
        source='ATT-04 matrix, arithmetic and port extensions in integrated/cost.py',
        energy='dimensionless assumptions defined in cost.proxy and cost.activity',capacity=config()['study'],
        DRAM='ATT-02 timing, matched to bundled IDRAM',PU='ATT-01',ACG='ATT-03',deployment=config()['study']['inherit']))
    save(d,'hardware_resource_ledger',ledger)
    save(d,'area_sensitivity',sensitivity)
    save(d,'area_breakdown',cache.values())
    save(d,'energy_activity_count',acts)
    save(d,'energy_breakdown',energies)
    save(d,'continuous_decode',steps)
    dyn=save(d,'kv_lifecycle_statistics',sums)
    allf=save(d,'all_static',allcases)
    return allf,dyn,pd.DataFrame(req),canonical

def frontier(frame,cols):
    z=frame[cols].to_numpy(dtype=float)
    return [not np.any(np.all(z<=r,axis=1)&np.any(z<r,axis=1)) for r in z]

def capacity(d,canonical,main):
    s=config()['study']
    ref=canonical['P0']['area_proxy']
    rows=[]
    for name,r in dict(canonical,Normal=dict(area_proxy=0,hw_id='none')).items():
        for share in s['capacity_costs']:
            loss=share*r['area_proxy']/ref
            step=s['capacity_granularity_rows']
            for model in 'AB':
                fraction=s['array_fraction']
                n=16384 if model=='B' else int(max(0,1-loss)*16384//step)*step
                rows.append(dict(method=name,hw_id=r['hw_id'],model=model,assumed_share=share,added_array_ratio=loss,
                    fixed_fraction=1-fraction,array_fraction=fraction,net_added_area=fraction*loss,base_area=1,
                    normalized_area=1+(fraction*loss if model=='B' else 0),rows_per_bank=n,
                    capacity_bank=n*1024,capacity_pch=n*16384,capacity_loss=1-n/16384,evidence='D'))
    cap=save(d,'dram_capacity_model',rows)
    m=main.copy()
    m['cost_factor']=m.area_proxy/ref
    perf=[]
    for share in s['capacity_costs']:
        for model in 'AB':
            x=m.copy()
            x['model']=model
            x['assumed_share']=share
            x['normalized_area']=1+share*s['array_fraction']*x.cost_factor if model=='B' else 1.
            x['capacity_bank']=16777216 if model=='B' else (np.maximum(0,1-share*x.cost_factor)*16384//step)*step*1024
            x['capacity_pch']=x.capacity_bank*16
            x['fits']=x.peak_page_end_B<=x.capacity_bank
            x['per_available_B']=np.where(x.fits,x.throughput/x.capacity_pch,np.nan)
            x['feasible_throughput']=x.throughput.where(x.fits)
            x['neg_capacity']=-x.capacity_pch
            x['front']=False
            for _,g in x[x.fits].groupby(['G','length']):
                x.loc[g.index,'front']=frontier(g,['cycles','area_proxy','energy_proxy','neg_capacity'])
            perf.append(x)
    result=pd.concat(perf,ignore_index=True)
    save(d,'performance_capacity',result)
    save(d,'pareto_front',result[result.front])
    save(d,'performance_area',m)
    save(d,'performance_energy',m[['case_id','method','length','G','tag','cycles','throughput','eff_energy','energy_proxy','edp']])

def multi(d,f,req):
    z=f[f.axis.isin(['multi','arrival','w1_fixed'])].copy()
    iso=f[f.axis=='isolated'].set_index('length').cycles
    req['isolated']=req.tokens.map(iso).where(req.axis=='multi')
    req.loc[req.axis=='w1_fixed','isolated']=f[(f.axis=='w1_fixed')&(f.batch==1)].cycles.item()
    req['slowdown']=req.latency/req.isolated
    save(d,'request_latency',req)
    z['mean_slowdown']=z.case_id.map(req.groupby('case_id').slowdown.mean())
    z['worst_slowdown']=z.case_id.map(req.groupby('case_id').slowdown.max())
    z['scenario']=z.tag.str.split('_').str[-1]
    z.loc[z.axis=='w1_fixed','scenario']='W1'
    z['budget']=z.tag.str.split('_').str[0]
    z['front']=False
    z['negative_rps']=-z.rps
    for _,g in z.groupby(['scenario','batch']):
        z.loc[g.index,'front']=frontier(g,['negative_rps','mean_latency','area_proxy'])
    save(d,'multistream_throughput',z)
    save(d,'multistream_pareto',z[z.front])
    for budget in ['fixed','provisioned']:
        save(d,budget+'_capacity_scaling',z[z.budget==budget])
    save(d,'arrival',z[z.axis=='arrival'])

def tables(d):
    f,dyn,req,canonical=rows(d)
    pick=lambda x:f[f.axis==x].copy()
    m=pick('main')
    assert len(m)==360
    for name in m.method.unique():
        b=m[m.method==name].set_index(['length','G']).cycles
        m['vs_'+name]=[b[L,g]/c for L,g,c in zip(m.length,m.G,m.cycles)]
    m['speedup']=1/m.vs_P0
    m['cycle_reduction']=1-m.vs_P0
    m['ablation']=np.select([m.method.isin(['T4mode','T1mode','Barrier','B3','B1']),m.method=='P0'],
                              ['execution','reference'],default='hardware')
    save(d,'overall_performance',m)
    desc='case_id method length shape attention G tag hw_id'.split()
    save(d,'baseline_comparison',m[m.method.isin(['B0','B1','B2','B3','B4','P0'])][desc+
        'cycles speedup cycle_reduction cold_cycles descriptor_cycles hw_storage_B area_proxy energy_proxy'.split()])
    save(d,'architecture_ablation',m[desc+'ablation max_heads mode n bg layout design arch cycles speedup cycle_reduction read_bytes state_physical local_merges pch_merges hw_storage_B ports area_proxy'.split()])
    save(d,'attention_type_comparison',m[desc+'cycles mode n useful pu_busy bandwidth reuse speedup read_bytes state_physical'.split()])
    save(d,'kv_traffic',m[desc+'logical_B logical_reads read_bytes allocated_B padding_B RD ACT PRE REFab hit_rate bandwidth reuse gather_read gather_write query_B output_physical'.split()])
    save(d,'pipeline_stall_breakdown',m[desc+'cycles useful pu_busy memory_wait timing_stall return_stall query_wait issue_stall soft_wait soft_queue_wait soft_exp_wait local_merge_cycles local_wait state_hold state_wait context_wait pcontext_wait fifo_wait increment tail'.split()])
    summary=[]
    for (name,group),g in pd.concat([m.assign(category='all'),m.assign(category=m.attention),m.assign(category=m.tag)]).groupby(['method','category']):
        summary.append(dict(method=name,category=group,count=len(g),geomean=np.exp(np.log(g.speedup).mean()),
            worst=g.speedup.min(),best=g.speedup.max(),wins=(g.speedup>1).sum(),ties=(g.speedup==1).sum(),
            losses=(g.speedup<1).sum(),negative_cases=' '.join(f'G{r.G}/L{r.length}' for r in g[g.speedup<1].itertuples())))
    save(d,'pair_summary',summary)
    a=pd.concat([m[m.method.isin(['P0','B3'])],pick('length')],ignore_index=True)
    a['gain']=a.set_index(['length','G']).index.map(a[a.method=='B3'].set_index(['length','G']).cycles)/a.cycles
    save(d,'sequence_length_sensitivity',a)
    save(d,'sharing_ratio_sensitivity',pick('sharing'))
    save(d,'t4_t8_comparison',pd.concat([pick('sharing'),pick('context'),m[m.method.isin(['P0','T4mode','B2'])]]))
    save(d,'kv_layout_comparison',pd.concat([m[m.method.isin(['P0','P1'])],dyn],ignore_index=True))
    save(d,'reduction_comparison',pd.concat([m[m.method.isin(['P0','P2','Barrier','B4'])],pick('reduction')]))
    save(d,'softmax_srnu_sensitivity',pd.concat([pick('units'),pick('long_units')]))
    save(d,'w1_fixed',pick('w1_fixed'))
    sup=pd.concat([pick('supply'),pick('matched')])
    k=['scope','supply','link','length']
    sup['speedup_1']=sup.cycles.groupby([sup[i] for i in k]).transform('first')/sup.cycles
    sup['bank_efficiency']=sup.speedup_1/sup.n
    sup['active_efficiency']=sup.speedup_1*sup.groupby(k).active_banks.transform('first')/sup.active_banks
    for name in ['bank_scaling','supply_sensitivity']:save(d,name,sup)
    x=pick('mapping')
    idx=['tag','length','G','batch','dim','capacity']
    x['gain_vs_M3']=x.set_index(idx).index.map(x[x.method=='M3'].set_index(idx).cycles)/x.cycles
    x['regret']=x.cycles/x.groupby(idx).cycles.transform('min')-1
    save(d,'mapping_generalization',x)
    o=pick('oracle')
    o['best_observed']=o.groupby(['hq','banks']).cycles.transform('min')
    o['gap']=o.cycles/o.best_observed-1
    save(d,'finite_oracle',o)
    save(d,'static_training',pick('training'))
    source=BASE.parent/'configs/qwen3_30b_a3b.yaml'
    spec=yaml.safe_load(source.read_text())['model']
    assert [spec[k] for k in ('num_attention_heads','num_key_value_heads','head_dim','max_position_embeddings')]==[32,4,128,40960]
    save(d,'workload_provenance',[dict(workload='W0',model='synthetic or out of model domain',arrival='synthetic'),
        dict(workload='W1',source=str(source.relative_to(BASE.parent)),sha256=sha(source),arrival='synthetic',simulation='FP16',**spec)])
    save(d,'model_workload_comparison',pd.concat([f[(f.workload=='W1')&f.axis.isin(['arrival','main','length','resident','w1_fixed'])],dyn[dyn.workload=='W1']]))
    multi(d,f,req)
    capacity(d,canonical,m)
    return f,m,dyn
