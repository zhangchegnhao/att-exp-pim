"""Stratified design. Deduplicate only exactly equal input dictionaries."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import defaultdict
from itertools import product
import json
from types import SimpleNamespace
from experiments.common import write_csv
from .acg import ACG
from .resources import ledger,cost


def matrix(s):
    v=s['matrix']
    def case(table,**options):
        return table,options
    for arch in 'ABCD':
        yield case('architecture_comparison',arch=arch,contexts=1 if arch in 'AC' else 2)
    for n in reversed(v['sequence']):
        for arch in 'ABCD':
            yield case('sequence_length_sensitivity',arch=arch,length=n,contexts=1 if arch in 'AC' else 2)
    for arch,fma,width in product('BD',v['lanes'],[32,64]):
        yield case('smu_lane_sensitivity',arch=arch,fma=fma,state_width=width)
    for fma,exp in product(v['lanes'],v['exp']):
        yield case('bottleneck',fma=fma,exp=exp)
    for exp,q in product(v['exp'],v['queues']):
        yield case('softmax_resource_sensitivity',exp=exp,queue=q)
    for key,vs in [('reduction',v['widths']),('exp_latency',v['latencies']),('exp_ii',v['intervals']),
                   ('io_pages',[1,2,4])]:
        for w in vs:
            yield case('softmax_resource_sensitivity',**{key:w})
    for exp,ii,reduction in product([1,4],[1,4],[1,8]):
        yield case('softmax_resource_sensitivity',exp=exp,exp_ii=ii,reduction=reduction,link=32,scope='bank')
    for g,policy,arrival in product([1,4,8],v['arbitration'],['block','head','stream']):
        yield case('softmax_queue_statistics',group=g,active=min(g,4),arbitration=policy,arrival=arrival,length=512,queue=4)
    for gamma,arch in product(v['gamma'],'BD'):
        yield case('gamma_generation',gamma=gamma,arch=arch)
    for arch,u,out,width in product('BD',v['contexts'],[1,2],[8,16]):
        yield case('context_depth_sensitivity',arch=arch,contexts=u,output_ports=out,context_width=width)
    for arch,scheme,sync in product('BD',['fixed','ready','fill'],[False,True]):
        yield case('scheduling',schedule=scheme,arch=arch,sync=sync)
    for arch,b,name in product('BD',v['blocks'],'DE'):
        yield case('block_size_sensitivity',arch=arch,block=b,layout=name)
    for layout,length,steps in product('DE',[0,31,128,1024,4096],[0,1,4,16]):
        if (not length and not steps) or (length and length>=1024 and steps>4):
            continue
        yield case('layout_pipeline_comparison',layout=layout,length=length,decode=steps)
    for name,u,k in product('DE',v['contexts'],[1,2]):
        yield case('layout_context',layout=name,contexts=u,slots=k,gather=k*4096,length=128,decode=4)
    for size,pages,fetch in product([1024,2048,4096,8192],[1,2],['none','demand','early']):
        yield case('gather_buffer_sensitivity',length=512,gather=size,pages=pages,fetch=fetch)
    for ports,fetch in product([1,2],['demand','early']):
        yield case('gather_buffer_sensitivity',length=512,gather_ports=ports,fetch=fetch)
    for bus,duplex in product(v['buses'],[False,True]):
        yield case('bg_bus_sensitivity',bus=bus,duplex=duplex)
    for group in v['groups']:
        for arch in 'ABCD':
            yield case('attention_type_comparison',arch=arch,contexts=1 if arch in 'AC' else 2,
                    group=group,active=min(group,4),length=512)
        for active in [1,2,4,8]:
            if active<=group:
                yield case('temporal_mode',length=256,group=group,active=active)
    for link,scope,arch in product(v['links'],['bg','bank'],'ABCD'):
        yield case('dram_supply_sensitivity',link=link,scope=scope,arch=arch,contexts=1 if arch in 'AC' else 2)
    shapes=[[16]*4,[16,16,16,12],[16,8,4,1]]+[[8]*k+[0]*(4-k) for k in range(1,5)]
    for loads,sync,arb in product(shapes,[True,False],['fifo','rr','ready']):
        yield case('bank_imbalance',loads=loads,length=sum(loads)*32,sync=sync,arbitration=arb,schedule='fixed')
    for quantum,layout,arch in product([1,4,8,16],'DE','ABD'):
        yield case('quantum_sensitivity',quantum=quantum,layout=layout,arch=arch,contexts=1 if arch=='A' else 2)
    for arch,layout,n,steps in product('AD','DE',[31,128,1024,4096],[1,4]):
        yield case('decode_choice',arch=arch,layout=layout,length=n,decode=steps,contexts=1 if arch=='A' else 2,
                   gamma='early',queue=4)
    for streams,sync,arb in product(v['streams'],[False,True],['fifo','rr','ready']):
        yield case('multistream_pipeline',streams=streams,sync=sync,arbitration=arb,length=129)
    for streams,slots,layout in product(v['streams'],[1,2],'DE'):
        yield case('vtb_pipeline_statistics',streams=streams,slots=slots,gather=slots*4096,
                   layout=layout,length=15,decode=3)
    for layout,u,arch in product('DE',v['contexts'],'BD'):
        yield case('iso_buffer',layout=layout,contexts=u,arch=arch)
    for n,g,arch,layout in product([129,512,1024],[1,4,8],'ABCD','DE'):
        yield case('selection_input',length=n,group=g,active=min(g,4),arch=arch,
                   contexts=1 if arch in 'AC' else 2,layout=layout)


def evaluate(s,options):
    sim=ACG(s,options)
    row=sim.run()
    options=vars(sim.c).copy()
    options['loads']='-'.join(map(str,options['loads']))
    options['gamma_word']=options.pop('gamma_bytes')
    row['reduction_stall']=row.pop('reduction')
    return dict(**options,**row,**ledger(s,sim.c)),sim.bankrows,sim.steps


def collect(s,root):
    raw=root/'raw'
    jobs=[]
    seen={}
    tables=defaultdict(list)
    for name,delta in matrix(s):
        opts={**s['default'],**delta}
        key=json.dumps(opts,sort_keys=True)
        if key not in seen:
            seen[key]=len(jobs)
            jobs.append(opts)
        idx=seen[key]
        if idx not in tables[name]:
            tables[name].append(idx)
    print('Unique simulations',len(jobs),flush=True)
    data={}
    with ProcessPoolExecutor(max_workers=s['matrix']['workers']) as pool:
        for i in range(4):
            data[i]=pool.submit(evaluate,s,jobs[i]).result()
        print('Core A/B/C/D',[data[i][0]['acg'] for i in range(4)],flush=True)
        group={pool.submit(evaluate,s,x):i for i,x in enumerate(jobs) if i>=4}
        for f in as_completed(group):
            i=group[f]
            try:
                data[i]=f.result()
            except Exception:
                print('Failed',i,jobs[i],flush=True)
                for future in group:
                    future.cancel()
                raise
            if len(data)%50==0:
                print('Completed',len(data),flush=True)
    rows=[]
    banks=[]
    steps=[]
    for i in range(len(jobs)):
        r,b,z=data[i]
        rows.append(dict(run=i,**r))
        banks.extend(dict(run=i,**x) for x in b)
        steps.extend(dict(run=i,**x) for x in z)
    out={k:[rows[i].copy() for i in indices] for k,indices in tables.items()}
    out.update(pipeline_performance=rows,bank_completion=banks,decode_steps=steps)
    annotate(s,out)
    for k,table in out.items():
        write_csv(raw/(k+'.csv'),table)
    print('Wrote',len(out),'tables',flush=True)


def annotate(s,out):
    v=s['matrix']
    rows=out['pipeline_performance']
    core=out['architecture_comparison']
    for r in core:
        r['speedup']=core[0]['acg']/r['acg']
        r['cycle_reduction']=1-1/r['speedup']
    out['ablation']=[]
    for a,b in ('AB','AC','BD','CD','AD'):
        x,y=[core['ABCD'.index(k)]['acg'] for k in (a,b)]
        out['ablation'].append(dict(pair=a+b,before=x,after=y,speedup=x/y,reduction=1-y/x))
    for r in out['attention_type_comparison']:
        r['attention']='MHA' if r['group']==1 else 'GQA' if r['group']<=8 else 'MQA'
        r['kv_heads']=1 if r['attention']=='MQA' else 64//r['group']
        r['query_heads']=r['kv_heads']*r['group']
    out['layer_work']=[dict(run=r['run'],attention=r['attention'],arch=r['arch'],group=r['group'],
            query_heads=64,kv_heads=r['kv_heads'],macs=r['macs']*r['kv_heads'],
            work=r['acg']*r['kv_heads'],traffic=r['read_bytes']*r['kv_heads'])
            for r in out['attention_type_comparison'] if r['query_heads']==64]
    for name,fields in {
      'pipeline_stage_breakdown':'qk pv soft_cycles soft_latency smu hidden exposed tail append acg',
      'pipeline_stall_breakdown':'issues memory fill operand raw context buffer_read buffer_write reduction_stall backpressure drain queue_stall soft_wait merge_blocked barrier context_full output_conflict vtb_wait state_wait idle gather_wait port_read port_write dependency gamma_stall',
      'buffer_capacity_breakdown':'query_rf weight_rf scores scalars outputs running accum latch pu_queues context_tags vtb_tags gamma_registers controller gather_sram vtb input_buffer weight_buffer state_buffer request_buffer active_tags gamma_queue logical_context bank_bytes bg_bytes acg_bytes',
      'hardware_resource_count':'fp16_mul reduction_add fp32_acc fp32_fma comparator local_exp mux_bits pu_controller_bits merge_control independent score_ports weight_ports state_ports output_access data_ports max_width sub_width sum_width exp_lanes bg_bus_bits arbiters bg_controller bank_bytes bg_bytes acg_bytes area_fma area_exp area_logic area_bits area_ports'
      }.items():
        out[name]=[{k:r[k] for k in ('run arch layout length group active contexts block '+fields).split()} for r in rows]
    out['area_sensitivity']=[]
    for r,price,ctrl in product(core,v['cost_bytes'],v['cost_control']):
        z=cost(s,r,price,ctrl)
        out['area_sensitivity'].append(dict(arch=r['arch'],run=r['run'],byte_price=price,
            control_price=ctrl,proxy=z,cycles=r['acg'],efficiency=1e6/(z*r['acg'])))
    out['buffer_feasibility']=[]
    out['architecture_selection']=[]
    for budget in v['budgets']:
        for r in out['iso_buffer']:
            fit=r['bank_bytes']<=budget
            out['buffer_feasibility'].append(dict(run=r['run'],arch=r['arch'],layout=r['layout'],
                budget=budget,required=r['bank_bytes'],contexts=r['contexts'],feasible=fit,
                cycles=r['acg'] if fit else None))
        groups=defaultdict(list)
        for r in out['selection_input']:
            groups[r['length'],r['group']].append(r)
        for (n,g),opts in groups.items():
            valid=[x for x in opts if x['bank_bytes']<=budget]
            row=dict(length=n,group=g,budget=budget,feasible=bool(valid))
            if valid:
                fastest=min(valid,key=lambda x:x['acg'])
                near=[x for x in valid if x['acg']<=fastest['acg']*(1+v['margin'])]
                chosen=min(near,key=lambda x:(x['bank_bytes'],x['acg']))
                def label(x):return x['arch']+'/'+x['layout']
                row.update(fastest=label(fastest),selected=label(chosen),cycles=chosen['acg'],
                    run=chosen['run'],uncertain=len(near)>1,near=','.join(map(label,near)))
            out['architecture_selection'].append(row)
