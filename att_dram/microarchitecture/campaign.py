from collections import defaultdict
from dataclasses import replace, asdict
from itertools import product

from experiments.common import write_csv
from .calibration import trio
from .model import Mode, STALLS
from .resources import resources, scenarios, cost, activity
from .simulator import measure, Phase


def modes(rs):
    return [Mode('fixed',1)] + [Mode(p,r) for p in ('temporal','spatial') for r in rs]


def att(g):
    return 'MHA' if g == 1 else 'GQA' if g < 16 else 'MQA'


def campaign(root,h,spec):
    v, c = spec['matrix'], spec['cost']
    raw = root/'raw'
    rows = defaultdict(list)
    g0, r0 = v['baseline_group'], v['max_active']
    core = trio(r0)
    base = modes([r for r in v['reuse'] if r<=r0])

    def sample(table, hw, group, options, variant='base', length=None):
        n = length or hw.block
        results = {}
        for m in options:
            results[m] = measure(hw,m,group,n)
        fixed = results[core[0]]['total_cycles']
        batch = []
        for m,r in results.items():
            temporal = results[Mode('temporal',m.r if m.pu!='fixed' else
                                    max(x.r for x in options if x.pu=='temporal'))]
            row = dict(id=len(rows[table])+1, variant=variant, attention=att(group), g=group,
                       mode=m.label, pu=m.pu, reuse=m.r, length=n, **asdict(hw), **r,
                       speedup_fixed=fixed/r['total_cycles'],
                       speedup_temporal=temporal['total_cycles']/r['total_cycles'],
                       temporal_ref=temporal['total_cycles'], **resources(hw,m))
            batch.append(row)
            rows[table].append(row)
        return batch

    for g in v['ratios']:
        for row in sample('pu_performance',h,g,base):
            for heads in sorted(set([v['total_heads']]+[x for x in v['ratios'] if att(x)=='MQA'])):
                if heads % g or (att(g)=='MQA') != (heads==g):
                    continue
                kv = heads//g
                rows['layer_aggregate'].append(dict(heads=heads,kv_heads=kv,g=g,attention=att(g),
                    mode=row['mode'],sum_bank_work=kv*row['total_cycles'],
                    sum_macs=kv*row['macs'],sum_kv_transferred=kv*row['transferred_kv_bytes']))
    for bw in v['bandwidths']:
        for latency in v['latencies']:
            sample('bandwidth_sensitivity',replace(h,bw=bw,latency=latency),g0,base)
    for f in v['feedbacks']:
        for name, changes in [('direct',dict(dots=1)), ('independent',{}),
                              ('partial',dict(dots=1,partials=v['partial_count'])),
                              ('deep_window',dict(latch=h.dots))]:
            sample('accumulator_sensitivity',replace(h,feedback=f,bw=max(v['bandwidths']),**changes),
                   g0,core,name)
    for mul,add in product(v['multipliers'],v['adders']):
        sample('pipeline_sensitivity',replace(h,mul=mul,add=add),g0,core)
    for bw in v['bandwidths']:
        sample('reuse_degree_sensitivity',replace(h,bw=bw),v['reuse_group'],modes(v['reuse']))
    for lanes in v['lanes']:
        for category in ('fixed_interface','scaled_word','scaled_interface','balanced'):
            scale = lanes/h.lanes
            changes = dict(lanes=lanes)
            if category != 'fixed_interface':
                changes.update(word=int(h.word*scale))
            if category in ('scaled_interface','balanced'):
                changes.update(bw=int(h.bw*scale))
            if category == 'balanced':
                changes.update(rf_width=int(h.rf_width*scale),rf_load=int(h.rf_load*scale))
            sample('mac_lane_sensitivity',replace(h,**changes),g0,core,category)
    for n in v['lengths']:
        sample('sequence_length_sensitivity',h,g0,core,'length',n)
    for d,b in product(v['dimensions'],v['blocks']):
        sample('sequence_length_sensitivity',replace(h,dim=d,block=b),v['odd_group'],core,'odd_tail',b+1)
    for name,change in v['buffers'].items():
        for bw in sorted({h.bw,max(v['bandwidths'])}):
            sample('buffer_sensitivity',replace(h,bw=bw,**change),v['reuse_group'],core,name)
    # Validate unified Temporal execution under a compact accumulator budget.
    for g,bw in product(v['ratios'],v['bandwidths']):
        r = min(g,r0)
        for name in ('baseline','compact_four_dots'):
            sample('candidate_check',replace(h,bw=bw,**v['buffers'][name]),g,modes([x for x in v['reuse'] if x<=r]),name)
    # Identical physical interfaces and buffer budgets for all three PU types.
    # Extra design points for cost-constrained comparisons.
    for lanes,r in product(v['lanes'], v['reuse']):
        options = trio(r)
        for row in sample('design_space',replace(h,lanes=lanes),v['reuse_group'],options):
            if r!=1 and row['pu']=='fixed':
                continue
            for bit,mux in scenarios(c):
                area = cost(row,c,(bit,mux))
                rows['area_sensitivity'].append(dict(mode=row['mode'],lanes=lanes,
                    bit=bit,mux=mux,cycles=row['total_cycles'],cost=area,
                    efficiency=row['throughput']/area))
    for bit,mux in scenarios(c):
        pool = [x for x in rows['area_sensitivity'] if (x['bit'],x['mux'])==(bit,mux)]
        for budget in c['budgets']:
            for family in ('F','T','S'):
                legal = [x for x in pool if x['mode'][0]==family and x['cost']<=budget]
                best = min(legal,key=lambda x:(x['cycles'],x['cost'])) if legal else {}
                rows['iso_area'].append(dict(budget=budget,family=family,bit=bit,mux=mux,
                    feasible=bool(legal),**{k:best[k] for k in ('mode','lanes','cycles','cost') if best}))
    for row in rows['reuse_degree_sensitivity']:
        for e in c['energy_kv_byte']:
            rows['activity_sensitivity'].append(dict(mode=row['mode'],bw=row['bw'],kv_weight=e,
                score=activity(row,c,e),macs=row['macs'],tree_adds=row['tree_adds'],
                acc_updates=row['acc_updates'],kv_bytes=row['transferred_kv_bytes']))
    projections = {
        'kv_read_traffic': 'useful_kv_bytes transferred_kv_bytes kv_words kv_reuse operand_delivery_bytes latch_read_bytes query_rf_bytes weight_rf_bytes accumulator_bytes score_bytes output_bytes partial_reads partial_writes partial_capacity',
        'pu_utilization': 'throughput utilization issue_rate issued_lane_util tail_slots speedup_fixed speedup_temporal',
        'stall_breakdown': 'issues ' + ' '.join(STALLS) + ' raw_ratio fifo_wait write_wait acc_conflict_beats',
    }
    for table, fields in projections.items():
        cols = ('id attention g mode pu reuse lanes bw word macs qk_cycles pv_cycles total_cycles lower_bound '+fields).split()
        rows[table] = [{k:x[k] for k in cols} for x in rows['pu_performance']]
    unique = {(x['mode'],x['lanes']): x for x in rows['design_space']}
    rows['hardware_resource_count'] = [dict(mode=m,lanes=l,**resources(replace(h,lanes=l),Mode(x['pu'],x['reuse'])))
                                       for (m,l),x in unique.items()]
    for name, a in rows.items():
        write_csv(raw/(name+'.csv'),a)
    for m in core:
        trace = []
        for phase in ('qk','pv'):
            Phase(h,m,g0,[True]*h.block,phase,trace).run()
        write_csv(root/'traces'/(m.label+'.csv'),sorted(trace,key=lambda r:(r['phase']=='pv',r['cycle'])))
    print('Core sweeps and traces written',flush=True)

    # Evaluate each legal degree, including eight-head extension. Report the
    # cycle winner separately from the set of efficiency winners across costs.
    for g in v['ratios']:
        legal = modes([r for r in v['reuse'] if r<=g])
        for bw,f in product(v['bandwidths'],v['feedbacks']):
            batch = sample('selection_grid',replace(h,bw=bw,feedback=f),g,legal)
            best = min(batch,key=lambda x:x['total_cycles'])
            wins = set()
            for sc in scenarios(c):
                winner = min(batch,key=lambda r:(r['total_cycles']*cost(r,c,sc), r['mode']))
                wins.add(winner['mode'])
            near = [x for x in batch if x['total_cycles']<=best['total_cycles']*(1+v['compare_tolerance'])]
            simple = min(near,key=lambda x:(x['reuse'],x['mode'][0]=='S',x['mode'][0]!='F'))
            rows['architecture_selection'].append(dict(g=g,bw=bw,feedback=f,fastest=best['mode'],
                best_cycles=best['total_cycles'],recommended=simple['mode'],
                near_cycles=simple['total_cycles'],efficiency_set='/'.join(sorted(wins)),
                uncertain=len(wins)>1,iso_context_r=min(g,r0)))
        print('Selection grid G =',g,flush=True)
    for name in ('selection_grid','architecture_selection'):
        write_csv(raw/(name+'.csv'),rows[name])
    return {k:len(a) for k,a in rows.items()}
