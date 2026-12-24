"""Stratified workload generator. A task owns its timing state from first to last command."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
from experiments.common import write_csv
from att_dram.microarchitecture.model import HW, ceil
from .joint import read_case
from .append import dynamic, stream_test
from .layout import Layout


def policy(name):
    return 'scatter' if name in 'ABE' else 'full'


def work(task):
    table,kind,key,m,h,args,opts = task
    if kind=='read':
        return table,dict(**key,**read_case(m,h,*args,**opts)),[]
    if kind=='stream':
        return table,dict(**key,**stream_test(m,h,*args,**opts)),[]
    steps = [] if kind=='dynamic' else None
    row = dynamic(m,h,*args,save=steps,**opts)
    return table,dict(**key,**row),[dict(table=table,**key,**x) for x in steps or []]


def tasks(spec):
    m,h,v = spec['memory'],HW(**spec['pu']),spec['matrix']
    g,r = v['group'],v['reuse']
    names = v['layouts']
    def make(table,*args,kind='read',key=None,hw=h,mem=m,**opts):
        return (table,kind,key or {},mem,hw,args,opts)

    for n in reversed(v['lengths']):
        for name in names:
            yield make('sequence_length_sensitivity',name,n,g,r)
    for n in reversed(v['lengths']):
        yield make('gather_budget_length','E',n,g,r,mem=dict(m,transpose=m['baseline_budget']))
    for name in names:
        yield make('layout_performance',name,h.block,g,r)
        for initial in v['initial']:
            for group in v['amortization_groups']:
                for steps in v['decode']:
                    yield make('amortization',name,initial,steps,group,min(group,r),policy(name),kind='dynamic')
        for st in (['scatter'] if name in 'AE' else ['scatter','full','partial']):
            for initial in v['initial'][:3]:
                yield make('dynamic_append',name,initial,max(v['decode']),g,r,st,kind='dynamic',
                           sub=min(v['token_tiles']) if st=='partial' else None)
    for tile in v['tiles']:
        yield make('tile_size_sensitivity','D',2*h.block,g,r,tile=tile)
        fill_length = (ceil(tile,h.block)-1)*m['banks']*h.block+min(tile,h.block)
        yield make('tile_append','D',0,fill_length,g,r,'full',tile=tile,kind='dynamic')
    for b in v['blocks']:
        yield make('compute_block_sensitivity','D',max(v['blocks']),g,r,hw=replace(h,block=b))
        for lanes,tile in product(v['lanes'],v['tiles']):
            for scaled in (False,True):
                ratio = lanes/h.lanes if scaled else 1
                hw = replace(h,lanes=lanes,block=b,word=int(h.word*ratio),
                             rf_width=int(h.rf_width*ratio),rf_load=int(h.rf_load*ratio))
                mem = dict(m,link=int(m['link']*ratio),local_width=int(m['local_width']*ratio))
                yield make('mac_tile_codesign','D',max(v['blocks']),g,r,tile=tile,hw=hw,mem=mem,
                    key=dict(scaled=scaled,ideal_pv_lane=tile/(ceil(tile,lanes)*lanes)))
                if tile<=b and not scaled:
                    yield make('gather_codesign','E',max(v['blocks']),g,r,tile=tile,hw=hw,
                               mem=dict(m,transpose=m['baseline_budget']))
    for align,tile,row in product(v['alignments'],v['tiles'],v['rows']):
        yield make('row_alignment_sensitivity','D',v['align_length'],g,r,tile=tile,
                   hw=replace(h,dim=v['align_dim']),mem=dict(m,alignment=align,row=row))
    for word,burst in product(v['words'],v['bursts']):
        for name in names:
            yield make('granularity_sensitivity',name,h.block,g,r,hw=replace(h,word=word),
                       mem=dict(m,burst=burst))
    for page,refresh,arb in product(['open','close'],[False,True],['fifo','row']):
        for name in names:
            yield make('timing_policy',name,h.block,g,r,mem=dict(m,page=page,refresh=refresh,arbitration=arb),
                       key=dict(arbitration=arb))
    for tok,feat in product(v['token_tiles'],v['feature_tiles']):
        yield make('transpose_buffer_sensitivity','C',0,h.block,g,r,'partial',kind='dynamic',
                   sub=tok,features=feat)
    for streams,slots,scope,copies,sub in product(v['streams'],v['slots'],['local','shared'],[1,2],
                                                [v['stream_tile'],min(v['token_tiles'])]):
        yield make('multistream_buffer',streams,slots,scope,copies,sub,v['stream_steps'],kind='stream')
    for group,mode in product(v['groups'],v['modes']):
        attention = 'MHA' if group==1 else 'GQA' if group<=8 else 'MQA'
        for name in names:
            for link in (v['links'] if name=='D' else [m['link']]):
                yield make('temporal_mode_selection',name,h.block,group,mode,mem=dict(m,link=link),
                    key=dict(attention=attention,kv_heads=1 if attention=='MQA' else max(v['groups'])//group,
                             query_heads=group if attention=='MQA' else max(v['groups']),ideal_bw=2*h.lanes/mode))
    for group,mode,link in product(v['groups'],v['modes'],v['links']):
        yield make('gather_budget_modes','E',h.block,group,mode,mem=dict(m,link=link,transpose=m['baseline_budget']))
    for pu,mode in [('fixed',1),('temporal',r),('spatial',r)]:
        yield make('representative_pu','D',h.block,g,mode,pu=pu)
    for arb in ('fifo','reads','writes','row'):
        for name in 'BCD':
            yield make('mixed_arbitration',name,h.tile-1,max(v['decode'])+1,g,r,
                       'partial' if name!='D' else 'full',sub=h.tile,
                       kind='dynamic',mem=dict(m,arbitration=arb))
    # Hold the local data budget constant across both short and longer decodes.
    for n,count,name,group in product(v['initial'],v['decode'],names,v['amortization_groups']):
        cap=m['baseline_budget']//(2*h.dim)
        st='scatter' if name in 'AE' else 'full' if name=='D' else 'partial'
        yield make('iso_lifecycle',name,n,count,group,min(group,r),st,kind='dynamic',key=dict(budget=m['baseline_budget']),
                   sub=cap if st=='partial' else None,mem=dict(m,transpose=m['baseline_budget']))
    for lanes,group,n,budget in product(v['lanes'],v['map_groups'],v['map_lengths'],v['budgets']):
        for name in names:
            mem = dict(m,baseline_budget=budget,transpose=min(m['transpose'],budget),gather=min(m['gather'],budget))
            cap = budget//(2*h.dim)
            target = h.block if name=='C' else h.tile
            st = ('scatter' if name in 'AE' else 'partial' if name=='B' or cap<target else 'full')
            yield make('budget_comparison',name,n,v['map_decode'],group,min(group,r),st,kind='dynamic',
                       hw=replace(h,lanes=lanes),mem=mem,sub=min(cap,target) if st=='partial' else None,
                       key=dict(budget=budget))


def collect(spec,dest):
    raw = dest/'raw'
    v,m = spec['matrix'],spec['memory']
    results = defaultdict(list)
    workload = list(tasks(spec))
    complete = {}
    print('Local simulations',len(workload),flush=True)
    with ProcessPoolExecutor(max_workers=v['workers']) as pool:
        futures = {pool.submit(work,task):i for i,task in enumerate(workload)}
        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                complete[idx] = fut.result()
            except Exception as ex:
                print('FAILED',workload[idx],repr(ex),flush=True)
                for job in futures:
                    job.cancel()
                raise RuntimeError(str(workload[idx])) from ex
            if len(complete)%300==0:
                print('Completed',len(complete),'/',len(workload),flush=True)
    for i in range(len(workload)):
        name,row,steps = complete[i]
        results[name].append(dict(run=i,**row))
        results['decode_steps'].extend(dict(run=i,**x) for x in steps)
    annotate(spec,results)
    for key,rows in results.items():
        write_csv(raw/(key+'.csv'),rows)
    print('Wrote joint experiments',flush=True)


def annotate(spec,results):
    m,v,h = spec['memory'],spec['matrix'],HW(**spec['pu'])
    base = results['layout_performance']
    costs = {x['layout']:x['cycles'] for x in base}
    for x in base:
        x['speedup_A'] = costs['A']/x['cycles']
        x['speedup_B'] = costs['B']/x['cycles']
        x['speedup_C'] = costs['C']/x['cycles']
    for key,cols in {
        'dram_command_count':'ACT PRE RD WR REFab bank_busy_cycles crossings',
        'row_buffer_statistics':'hit miss conflict hit_rate crossings',
        'bandwidth_statistics':'qk_bw pv_bw effective_bw peak_link_bw link transferred useful_bytes',
        'pu_utilization':'macs issues utilization lane_util pv_lane_util stall_ratio',
        'hardware_resource_count':'vtb_bytes gather_bytes metadata latch_bytes partial_capacity system_context score_bytes weight_bytes running_reserved block_scalar mapping_bytes valid_bytes local_ports transpose_mux_bits controller_bits address_kind',
    }.items():
        results[key] = [{k:r[k] for k in ['layout','run','length','cycles']+cols.split()} for r in base]
    results['storage_efficiency'] = [{k:r[k] for k in
        ('run','layout','length','dim','tile','alignment','row_size','logical_bytes','allocated_bytes',
         'overhead','tile_or_reserve_padding','page_waste','storage_efficiency')}
         for r in results['sequence_length_sensitivity']+results['row_alignment_sensitivity']]
    results['read_write_amplification'] = [{k:r[k] for k in
        ('run','layout','initial','steps','strategy','read_amp','write_amp','read_bytes','write_bytes',
         'masked_bytes','useful_read','useful_all_writes','rmw_reads')} for r in results['dynamic_append']]
    for name in v['layouts']:
        a = Layout(name,h.dim,h.block,h.tile,h.block,h.word,m)
        for t in range(h.block):
            for f in range(h.dim):
                addr = a.address(True,t,f)
                results['address_mapping'].append(dict(layout=name,t=t,f=f,address=addr,
                    relative=addr-a.vbase,**a.decode(addr)))
    for r in results['temporal_mode_selection']:
        if r['query_heads']==max(v['groups']) and r['link']==m['link']:
            results['aggregate_work'].append(dict(layout=r['layout'],attention=r['attention'],
                g=r['g'],mode=r['mode'],query_heads=r['query_heads'],kv_heads=r['kv_heads'],
                bank_work=r['cycles']*r['kv_heads'],macs=r['macs']*r['kv_heads'],
                transferred=r['transferred']*r['kv_heads']))
    groups = defaultdict(list)
    for x in results['budget_comparison']:
        assert x['extra_buffer']<=x['budget']
        groups[x['lanes'],x['g'],x['initial'],x['budget']].append(x)
    for (lanes,g,n,budget),choices in groups.items():
        winners = set()
        for w in v['storage_weights']:
            def score(x):
                return 1+w*(x['extra_buffer']+x['metadata']+x['mapping_bytes']+x['valid_bytes'])+v['mux_weight']*x['transpose_mux_bits']+v['port_weight']*x['local_ports']
            for x in choices:
                results['cost_sensitivity'].append(dict(run=x['run'],layout=x['layout'],lanes=lanes,
                    g=g,initial=n,budget=budget,weight=w,cost=score(x),cycle_cost=x['total']*score(x)))
            winners.add(min(choices,key=lambda x:x['total']*score(x))['layout'])
        fastest = min(choices,key=lambda x:x['total'])
        near = [x for x in choices if x['total']<=fastest['total']*(1+v['tolerance'])]
        pick = min(near,key=lambda x:(x['extra_buffer'],x['total']))
        results['layout_selection'].append(dict(lanes=lanes,g=g,initial=n,budget=budget,
            fastest=fastest['layout'],best=fastest['total'],selected=pick['layout'],cycles=pick['total'],
            strategy=pick['strategy'],near='/'.join(x['layout'] for x in near),
            cost_winners='/'.join(sorted(winners)),uncertain=len(winners)>1 or len(near)>1))
