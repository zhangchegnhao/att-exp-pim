"""Staged host-side selection. Evaluation always calls the mapped event engine."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace,asdict
from itertools import product
from time import perf_counter_ns
import tracemalloc,hashlib,json,math
from pathlib import Path
from experiments.common import write_csv,write_json
from att_dram.microarchitecture.model import ceil
from .api import execute
from .placement import AttentionWorkload as W,deploy
from .policy import Costs,fixed,baseline,allocation,candidates,runtime,Sharing_Cost
from .decode import sequence
from .supply import check_trace


def uid(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:20]


def timeit(fn,n=1):
    start=perf_counter_ns()
    for _ in range(n):result=fn()
    return result,(perf_counter_ns()-start)//n


def worker(s,w,p,hw):
    start=perf_counter_ns()
    values=execute(s,w,p,hw)
    return (*values,perf_counter_ns()-start)


class Study:
    def __init__(self,s,d,supply):
        self.s,self.d,self.v=s,d,s['matrix']
        self.hw=s['hardware']
        self.cost=Costs(s,supply)
        self.points={}
        self.axes=defaultdict(list)
        self.results={}
        self.times=[]
        self.failures=[]
        self.features={}
        self.plans={}
        self.splits={}
        self.memory={}
        self.train=[]
        self.oracle=[]
        self.gaps=[]

    def add(self,axis,w,p,hw=None,method='fixed',feat=None,**labels):
        hw=hw or self.hw
        obj=(asdict(w),asdict(p),hw)
        i=uid(obj)
        if i not in self.points:
            self.points[i]=(w,p,hw)
            self.plans[i]=dict(workload=w.info(),plan=asdict(p),hardware=hw)
            self.features[i]=feat if feat is not None else self.cost.features(w,p,hw)
        row=dict(id=i,method=method,**labels)
        row['case_id']=uid([axis,row])
        self.axes[axis].append(row)
        return i

    def drain(self,pool):
        remaining=[i for i in self.points if i not in self.results]
        def weight(i):
            w,p,hw=self.points[i]
            return w.macs*(1+1/p.mode)
        jobs={pool.submit(worker,self.s,*self.points[i]):i for i in sorted(remaining,key=weight,reverse=True)}
        print('measure',len(jobs),'points',flush=True)
        for f in as_completed(jobs):
            i=jobs[f]
            try:self.results[i]=f.result()
            except Exception:
                w,p,hw=self.points[i]
                print('FAILED',i,w,p.info(),hw,flush=True)
                raise
            if len(self.results)%100==0:
                write_json(self.d/'progress.json',dict(points=len(self.results),planned=len(self.points)))
            if len(self.results)%50==0 or self.points[i][0].length>=32768:
                print('done',len(self.results),i,flush=True)

    def training(self,pool):
        v=self.v
        for L,top,g,n in product(v['calibration_lengths'],v['topologies'],v['calibration_groups'],[1,2,4]):
            w=W(8,8//g,L)
            hw=dict(self.hw,supply=top)
            for t in sorted({1,g}):
                self.add('accuracy',w,fixed(w,hw,n,t),hw,split='calibration',cohort=f'{L}-{top}-{g}')
        for kv in v['shapes']:
            w=W(v['main_hq'],kv,v['training_length'])
            for n in v['training_n']:
                for t in sorted({min(4,w.g),min(8,w.g)}):
                    for g in sorted({ceil(n,4),min(4,n)}):
                        self.add('static_training',w,fixed(w,self.hw,n,t,g),method='M6')
        self.drain(pool)
        ids=[r['id'] for r in self.axes['accuracy']]
        self.cost.fit([self.features[i] for i in ids],[self.results[i][0]['cycles'] for i in ids])
        for kv in v['shapes']:
            ids=[r['id'] for r in self.axes['static_training'] if self.points[r['id']][0].hkv==kv]
            i=min(ids,key=lambda i:self.results[i][0]['cycles'])
            self.cost.static[kv]=self.points[i][1].info()
        print('calibrated',self.cost.coef,'static',self.cost.static,flush=True)

    def search(self,w,hw,oracle=False,width=None):
        # Build reduction entries outside host decision timing, then measure a warm query.
        c=self.cost
        generate=lambda:candidates(self.s,w,hw,width,oracle)
        pool,attempts=generate()
        for p in pool:c.features(w,p,hw)
        (pool,_),create=timeit(generate)
        fs,look=timeit(lambda:[c.features(w,p,hw) for p in pool])
        (_,rank),sort=timeit(lambda:c.choose(w,hw,pool,fs),self.v['timing_repeats'])
        key=uid([asdict(w),hw,width,oracle])
        if key not in self.memory:
            tracemalloc.start()
            other,_=generate()
            temp=[c.features(w,p,hw) for p in other]
            c.choose(w,hw,other,temp)
            self.memory[key]=tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        return pool,fs,dict(search_id=key,candidate_count=len(pool),attempts=attempts,pruned=attempts-len(pool),
            prune_ratio=1-len(pool)/attempts,placement_ns=create,table_ns=look//len(fs),evaluate_ns=look,
            ranking_ns=sort,search_ns=create+look+sort,peak_bytes=self.memory[key],eval_count=len(fs))

    def selected(self,w,hw,axis='main',oracle=False,ablate=False):
        pool,fs,search=self.search(w,hw,oracle)
        c=self.cost
        methods=['Proposed'] if axis!='main' else self.v['policies']
        chosen={}
        for m in methods+([f'A{i}' for i in range(8)] if ablate else []):
            stat=search
            if m in ['M0','M1','M2','M3','M6']:
                def simple():
                    if m=='M6':
                        x=c.static[w.hkv]
                        return fixed(w,hw,x['n'],x['mode'],x['bg'])
                    return baseline(self.s,w,hw,m)
                p,elapsed=timeit(simple)
                stat=dict(search_id=uid([search['search_id'],m]),candidate_count=1,attempts=1,pruned=0,
                          prune_ratio=0,eval_count=0,placement_ns=elapsed,table_ns=0,evaluate_ns=0,
                          ranking_ns=0,search_ns=elapsed,peak_bytes=None)
            else:
                flags={'A0':(0,0,0),'A1':(1,0,0),'A2':(0,1,0),'A3':(0,0,1),
                       'A4':(1,1,0),'A5':(1,0,1),'A6':(0,1,1),'A7':(1,1,1),
                       'M4':(1,0,0),'M5':(1,1,0)}.get(m,(1,1,1))
                if m=='Greedy':
                    gp,gf,stat=self.search(w,hw,width=1)
                else:gp,gf=pool,fs
                (idx,rank),elapsed=timeit(lambda:c.choose(w,hw,gp,gf,flags),self.v['timing_repeats'])
                stat=dict(stat,ranking_ns=elapsed,search_ns=stat['placement_ns']+stat['evaluate_ns']+elapsed)
                p=gp[idx]
            _,sched=timeit(lambda:runtime(w,p,hw),self.v['timing_repeats'])
            target='mapping_ablation' if m.startswith('A') else axis
            i=self.add(target,w,p,hw,m)
            chosen[m]=i
            self.times.append(dict(id=i,axis=target,method=m,decision_ns=sched,simulation_calls=1,**stat))
        if oracle:
            ids=[self.add('oracle_candidates',w,p,hw,'Oracle',f,cohort=search['search_id']) for p,f in zip(pool,fs)]
            self.oracle.append((search,chosen['Proposed'],ids))
        return self.points[chosen['Proposed']][1]

    def matrix(self):
        v=self.v
        for L in v['lengths']:
            w=W(4,1,L,scope='single_group')
            p=self.selected(w,self.hw,'length_policy')
            for m,plan in [('Proposed',p),('M0',baseline(self.s,w,self.hw,'M0'))]:
                self.add('sequence_length_sensitivity',w,plan,method=m)
        for L,kv in product(v['main_lengths'],v['shapes']):
            w=W(32,kv,L)
            self.selected(w,self.hw,ablate=True)
            for m in ['M0','M1','M2','G','HT']:
                self.add('fixed_mapping',w,baseline(self.s,w,self.hw,m),method=m)
        for top,bw,n in product(v['topologies'],v['links'],v['banks']):
            hw=dict(self.hw,supply=top,link=bw)
            w=W(4,1,1024,scope='single_group')
            for g in sorted({ceil(n,4),min(n,4)}):
                self.add('bank_scaling',w,fixed(w,hw,n,4,g),hw)
            w=W(8,1,v['profile_length'])
            for t in [4,8]:
                self.add('supply_sensitivity',w,fixed(w,hw,n,t),hw)
        for bw,n in product(v['links'],v['banks']):
            h=dict(self.hw,link=bw,short_timing=True)
            w=W(4,1,1024,scope='single_group')
            self.add('timing_control',w,fixed(w,h,n,4),h,'shared_short')
        for top,bw in product(v['topologies'],v['links']):
            for kv in [8,2,1]:
                w=W(8,kv,v['profile_length'])
                self.selected(w,dict(self.hw,supply=top,link=bw),'adaptive_supply')
        for g in v['groups']:
            w=W(g,1,v['profile_length'],scope='single_group')
            for mode in v['modes']:
                if mode<=g:
                    self.add('sharing_ratio_sensitivity',w,fixed(w,self.hw,4,mode))
            for L in [33,128,512]:
                w=W(g,1,L,scope='single_group')
                self.selected(w,self.hw,'sharing_policy')
        for h,d in product(v['layer_heads'],v['dims']):
            for kv in [h,h//4,1]:
                w=W(h,kv,v['short_shape_length'],dim=d)
                self.selected(w,self.hw,'shape')
        for n,t,design in product(v['banks'],[4,8],['R0','R3']):
            w=W(8,1,512)
            for g in sorted({ceil(n,4),min(4,n)}):
                hw=dict(self.hw,design=design)
                self.add('reduction_sensitivity',w,fixed(w,hw,n,t,g),hw)
        for design in ['R0','R3']:
            for field,vals in [('pch',v['pch_widths']),('fifo',v['buffers']),('pcontexts',v['buffers']),('remote',v['buffers'])]:
                for x in vals:
                    hw=dict(self.hw,design=design,**{field:x})
                    w=W(8,1,512)
                    self.add('reduction_resources',w,fixed(w,hw,16,8),hw,field=field,value=x)
        for h,banks in product(v['oracle_heads'],v['oracle_banks']):
            self.selected(W(h,1,v['oracle_length']),dict(self.hw,banks=banks),'small',oracle=True)
        for split,L in [('validation',v['validation_length']),('test',v['test_length'])]:
            for top,g in product(v['topologies'],[1,2,4,8]):
                w=W(8,8//g,L)
                hw=dict(self.hw,supply=top,link=8 if split=='test' else 16)
                for n,t in product(v['banks'],sorted({1,min(4,g),g})):
                    p=fixed(w,hw,n,t)
                    self.add('accuracy',w,p,hw,split=split,cohort=f'{L}-{top}-{g}')
        self.system_cases()

    def system_cases(self):
        v=self.v
        for top in ['S1','S2']:
            for kv in [32,8,4,1]:
                w=W(32,kv,128)
                hw=dict(self.hw,supply=top)
                self.selected(w,hw,'topology_main')
                for m in ['M3','M6']:
                    x=self.cost.static[kv]
                    p=baseline(self.s,w,hw,m) if m=='M3' else fixed(w,hw,x['n'],x['mode'],x['bg'])
                    self.add('topology_main',w,p,hw,m)
        for batch in v['streams']:
            hw=dict(self.hw,stream_limit=v['stream_slots'])
            for scenario in ['uniform','mixed','hot','offset','uneven']:
                if scenario=='uneven':
                    hw=dict(hw,uneven=[16384 if i%4==0 else 1048576 for i in range(16)])
                lengths=tuple(v['stream_lengths'][i%3] for i in range(batch)) if scenario in ('mixed','offset') else ()
                times=tuple(v['arrival_gap']*i for i in range(batch)) if scenario=='offset' else ()
                w=W(4,1,65,batch=batch,lengths=lengths,arrivals=times)
                for sched in v['schedules']:
                    if scenario=='uneven' and batch>8:
                        hw=dict(hw,uneven=[65536 if i%4==0 else 1048576 for i in range(16)])
                    try:p=fixed(w,hw,4,hot=scenario=='hot',schedule=sched)
                    except ValueError:
                        self.failures.append(dict(case='streams',batch=batch,scenario=scenario,schedule=sched))
                        continue
                    self.add('multistream_mapping',w,p,hw,sched,scenario=scenario)
            for k in (2,4):
                w=W(4,k,33,batch=batch)
                h=dict(hw,uneven=[])
                self.add('stream_groups',w,fixed(w,h,2,schedule='interleaved'),h)
        for L in v['stream_lengths']:
            w=W(4,1,L)
            self.add('isolated',w,fixed(w,self.hw,4))
        for cap in v['banks_capacity']:
            hw=dict(self.hw,capacity=cap)
            w=W(8,2,512)
            try:self.selected(w,hw,'kv_capacity')
            except ValueError as e:self.failures.append(dict(case='capacity',capacity=cap,error=str(e)))
        for limit in [4,8]:
            for g in [4,8,16,32]:
                w=W(g,1,128)
                for top in v['topologies']:
                    hw=dict(self.hw,max_heads=limit,supply=top)
                    self.selected(w,hw,'context_policy')
                for t in v['modes']:
                    if t<=min(g,limit):
                        hw=dict(self.hw,max_heads=limit)
                        self.add('context_capacity_sensitivity',w,fixed(w,hw,4,t),hw)
            batch=v['running_budget']//(520*limit)
            w=W(8,1,65,batch=batch)
            hw=dict(self.hw,max_heads=limit,stream_limit=batch)
            self.add('iso_running',w,fixed(w,hw,4,schedule='interleaved'),hw)
        for lay,n in product('DE',[1,4]):
            hw=dict(self.hw,layout=lay)
            w=W(8,2,129,layout=lay)
            self.add('layout_mapping_comparison',w,fixed(w,hw,n),hw)
        for lay,des in product('DE',['R0','R3']):
            hw=dict(self.hw,dual_layout=True,dual_reduction=True,layout=lay,design=des)
            w=W(8,1,512,layout=lay)
            self.add('joint_hardware',w,fixed(w,hw,16),hw)
        for kw in [dict(layout='D',design='R0'),dict(layout='E',design='R0'),dict(layout='D',design='R3')]:
            hw=dict(self.hw,**kw)
            w=W(8,1,512,layout=hw['layout'])
            self.add('joint_hardware',w,fixed(w,hw,16),hw)
        import yaml
        model=yaml.safe_load((Path(__file__).resolve().parents[2]/'configs/qwen3_30b_a3b.yaml').read_text())['model']
        for name,h,k,d,origin in [(model['name'],model['num_attention_heads'],model['num_key_value_heads'],model['head_dim'],'configs/qwen3_30b_a3b.yaml'),
             ('Synthetic MHA',32,32,128,'synthetic'),('Synthetic MQA',32,1,128,'synthetic')]:
            for L in v['main_lengths']:
                w=W(h,k,L,dim=d)
                for row in self.axes['main']:
                    if self.points[row['id']][0]==w:
                        self.add('representative_models',w,self.points[row['id']][1],method=row['method'],model=name,origin=origin)

    def output(self):
        raw=self.d/'raw'
        tables=self.d/'cost_tables'
        def save(k,rows):write_csv(raw/(k+'.csv'),rows)
        save('candidate_search_statistics',self.times)
        save('algorithm_overhead',self.times)
        save('capacity_rejections',self.failures)
        write_json(self.d/'mapping_plans/all.json',self.plans)
        write_json(raw/'axes.json',self.axes)
        write_json(tables/'model.json',dict(coefficients=self.cost.coef,static=self.cost.static,
            reduction=[dict(key=k,values=v) for k,v in self.cost.red.items()]))
        write_csv(tables/'reduction.csv',[dict(zip('banks bgs heads dim skew design pch pcontexts fifo remote tail state_physical pch_beats bg_beats pch_ops norm_service'.split(),k+v)) for k,v in self.cost.red.items()])
        keys=set()
        rows={}
        requests=[]
        loads=[]
        bgloads=[]
        hwrows=[]
        pages=[]
        isolated={self.points[z['id']][0].length:self.results[z['id']][0]['cycles'] for z in self.axes['isolated']}
        for i,(w,p,hw) in self.points.items():
            z,res,req,load,t=self.results[i]
            feat=self.features[i]
            for n in {min(L-k*32,32) for L in w.sizes for k in range(ceil(L,32))}:
                keys.add((w.g,p.mode,w.dim,n,16,hw['max_heads']))
            info=w.info()
            info['kv_residency']=info.pop('residency')
            r=dict(id=i,**info,**{k:v for k,v in p.info().items() if k!='layout'},
                **{k:hw[k] for k in ('supply','link','banks','max_heads','capacity','pch','remote','pcontexts','fifo',
                    'dual_layout','dual_reduction','stream_limit','slots','gather')},**z,
                **{k:res[k] for k in ('meta_B','allocated_B','padding_B','row_fragment_B','storage_eff','proxy1','hw_storage_B','physical_bank')},
                predicted=self.cost.score(feat),simulation_ns=t)
            r['short_timing']=hw.get('short_timing',hw['supply']!='S0')
            r.update({'estimate_'+k:v for k,v in feat.items()})
            rows[i]=r
            hwrows.append(dict(id=i,**p.info(),**res))
            for x in req:
                base=isolated.get(x['length']) if w.hq==4 and w.hkv==1 and p.n==4 and p.mode==4 and hw['supply']=='S0' else None
                requests.append(dict(id=i,**x,wait=x['first']-x['arrival'],isolated=base,slowdown=x['latency']/base if base else None))
            per=Counter()
            for rr,j,k,b,x in p.extents:
                n=min(32,w.sizes[rr]-k*32)
                per[b]+=128*w.dim
                pages.append(dict(id=i,request=rr,kv=j,block=k,first_token=k*32,valid=n,bank=b,bg=b//4,
                      die_proxy=0,pch=0,rank=0,local_bank=b%4,K=b*16777216+x,V=b*16777216+x+64*w.dim,
                      K_row=x//1024,V_row=(x+64*w.dim)//1024,column=x%1024//32,shard=p.shard,layout=p.layout))
            for x in load:
                b=x['bank']
                cap=(hw['uneven'] or [hw['capacity']]*hw['banks'])[b]
                assert per[b]<=cap
                loads.append(dict(id=i,capacity=cap,allocated=per[b],**x))
            for bg in sorted({x['bg'] for x in load}):
                subset=[x for x in load if x['bg']==bg]
                bgloads.append(dict(id=i,bg=bg,**{k:sum(x[k] for x in subset) for k in ['macs','read_B','memory','issue_stall']},
                         allocated=sum(per[x['bank']] for x in subset)))
        save('performance',rows.values())
        save('request_completion',requests)
        save('bank_allocation',loads)
        save('bg_allocation',bgloads)
        save('hardware_resource_count',hwrows)
        save('kv_placement',pages)
        save('token_sharding',({k:x[k] for k in ('id','request','kv','block','first_token','valid','bank','shard')} for x in pages))
        write_csv(tables/'sharing.csv',[dict(zip('G R d valid lanes budget'.split(),k),**Sharing_Cost(*k)) for k in sorted(keys)])
        for axis,records in self.axes.items():
            save(axis,({**rows[x['id']],**x} for x in records))
        for k,fields in [('kv_read_traffic','logical_kv logical_reads read_bytes reuse gather_B vtb_bypass'),
                 ('supply_resource_utilization','supply link commands command_util supply_util consumed_bw estimate_sustainable memory_wait timing_stall return_stall raw_stall pu_busy useful imbalance'),
                 ('reduction_cost','design n bg effective_banks state_count state_physical reduction_ops tail increment issue_stall pcontext_occupancy fifo_occupancy remote_occupancy local_only cycles'),
                 ('workload_characterization','attention scope hq hkv G length dim batch logical_kv mode logical_reads useful_macs')]:
            save(k,({f:r[f] for f in ('id '+fields).split()} for r in rows.values()))
        out=[]
        for stat,i,ids in self.oracle:
            fastest=min(ids,key=lambda x:rows[x]['cycles'])
            chosen=rows[i]
            assert i in ids
            out.append(dict(**stat,id=i,oracle_id=fastest,hq=chosen['hq'],banks=chosen['banks'],
                 selected=chosen['cycles'],oracle=rows[fastest]['cycles'],full_simulation_calls=len(ids),
                 simulation_ns=sum(rows[a]['simulation_ns'] for a in ids),
                 gap=chosen['cycles']/rows[fastest]['cycles']-1))
        save('oracle_comparison',out)
        for x in self.axes['main']:
            if x['method']!='Proposed':continue
            i=x['id']
            r=rows[i]
            write_json(self.d/f"mapping_plans/H{r['hq']}_KV{r['hkv']}_L{r['length']}.json",dict(id=i,**self.plans[i]))

    def trace(self,exe,tmp):
        traces=self.d/'traces'
        checks=[]
        for top in self.v['topologies']+['shared_short']:
            w=W(8,2,129)
            hw=dict(self.hw,supply=top) if top!='shared_short' else dict(self.hw,short_timing=True)
            p=fixed(w,hw,4,4,2)
            z,_,sim=execute(self.s,w,p,hw,True)
            count=check_trace(sim.d,exe,tmp)
            name='joint_'+top
            ordered=sorted(sim.rows,key=lambda x:x['cycle'])
            write_csv(traces/(name+'.csv'),ordered)
            write_csv(traces/('dram_'+top+'.csv'),sim.d.trace)
            write_json(self.d/'mapping_plans'/(name+'.json'),dict(workload=w.info(),plan=asdict(p),hardware=hw))
            checks.append(dict(trace=name,commands=count,events=len(ordered),cycles=z['cycles']))
        write_csv(self.d/'raw/trace_replay.csv',checks)

    def dynamic(self,pool,exe,tmp):
        v=self.v
        cases=[]
        for layout,n,batch in product('DE',[1,4],v['decode_batch']):
            for size in v['vtb_slots'] if layout=='D' else v['gather_bytes']:
                hw=dict(self.hw,layout=layout,stream_limit=max(v['decode_batch']))
                hw['slots' if layout=='D' else 'gather']=size
                w=W(4,1,v['prefix'],batch=batch,layout=layout)
                # Concentrated streams intentionally stress the same VTB domain.
                cases.append(('layout',w,fixed(w,hw,n,4,hot=True),hw,'static'))
        for action in v['growth_policy']:
            w=W(8,1,v['migration_prefix'])
            cases.append(('migration',w,fixed(w,self.hw,1,4),self.hw,action))
        tasks=[pool.submit(sequence,self.s,hw,w,p,v['decode_steps'],action,kind=='migration')
               for kind,w,p,hw,action in cases]
        rows=[]
        steps=[]
        details={}
        for item,f in zip(cases,tasks):
            kind,w,p,hw,a=item
            i=uid([kind,asdict(w),asdict(p),hw,a])
            details[i]=dict(kind=kind,workload=w.info(),plan=asdict(p),hardware=hw,action=a,steps=v['decode_steps'])
            z,history,d=f.result()
            if kind=='migration':
                z['commands']=check_trace(d,exe,tmp)
                write_csv(self.d/'traces'/('movement_'+a+'.csv'),d.trace)
            for h in history:steps.append(dict(id=i,**h))
            rows.append(dict(id=i,kind=kind,action=a,layout=w.layout,banks=p.n,batch=w.batch,
                 slots=hw['slots'],gather=hw['gather'],steps=v['decode_steps'],**z))
        write_json(self.d/'mapping_plans/dynamic.json',details)
        write_csv(self.d/'raw/decode_steps.csv',steps)
        write_csv(self.d/'raw/decode.csv',rows)
        mig=[r for r in rows if r['kind']=='migration']
        for r in mig:
            saving=(mig[0]['total']-r['total']+r['migration'])/r['steps']
            r['observed_delta']=r['total']-mig[0]['total']
            r['break_even_estimate']=math.ceil(r["migration"]/saving) if saving>0 and r['migration'] else None
        write_csv(self.d/'raw/migration_cost.csv',mig)

    def run(self,exe,tmp):
        with ProcessPoolExecutor(self.v['workers']) as pool:
            self.training(pool)
            self.matrix()
            self.drain(pool)
            self.output()
            self.dynamic(pool,exe,tmp)
        self.trace(exe,tmp)
        write_json(self.d/'progress.json',dict(points=len(self.results),planned=len(self.points)))
        print('All measured',len(self.results),flush=True)
