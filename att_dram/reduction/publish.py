"""Derived tables. Only compare points representing identical workloads."""
from itertools import product
from experiments.common import write_csv
from .resources import inventory,area
from .cost import Reduction_Cost


def tables(s,d,rows,axes):
    v=s['matrix']
    raw=d/'raw'
    resources=[]
    areas=[]
    def dataset(k):
        return [rows[i] for i in axes[k]]
    def save(k,data):
        write_csv(raw/(k+'.csv'),data)
    for i,r in rows.items():
        opt={k:r[k] for k in s['default']}
        hw=inventory(s,opt)
        resources.append(dict(id=i,**opt,**hw))
        for byte,fma in product(v['area_bytes'],v['area_fma']):
            z=area(s,hw,byte,fma)
            areas.append(dict(id=i,design=r['design'],T_coupled=r['T_coupled'],**z))
            if byte==v['area_bytes'][1] and fma==v['area_fma'][1]:
                r.update(hw,proxy=z['proxy'])
        r['profile']='compact' if r['fifo']==2 and r['remote']==1 and r['send']==1 else (
                     'tuned' if r['gamma_mode']=='early' and r['send']==1 else 'base')
        r['type']='MHA' if r['group']==1 else 'GQA' if r['group']<=8 else 'MQA' if r['kv_groups']==1 else 'GQA'
        r['logical_head_bytes']=r['logical_bytes']/r['heads']
        r['gamma_wire']=r['scalar_physical']+r['gamma_physical']
        r['credit_stall']=sum(r[k+'_wait'] for k in ('pcontext','remote','gateway','send','fifo','bcontext'))
        r['bus_stall']=sum(r[k+'_wait'] for k in ('bg','pch','dedicated','peer'))
        assert r['Incremental_Reduction_Overhead']==r['tail']+r['local_shift']
        assert r['T_last_local_state']+r['exposed_bg']+r['exposed_pch']+r['exposed_norm']==r['T_coupled']
    save('hardware_resource_count',resources)
    save('area_sensitivity',areas)
    for k in axes:
        save(k,dataset(k))
    def subset(k,fields):
        keys=('id design level length participants group active streams T_coupled '+fields).split()
        save(k,({x:r[x] for x in keys} for r in rows.values()))
    subset('state_traffic','logical_bytes transfer_bytes state_payload state_physical state_packets transfers header_bytes padding bank_bank bank_bg inter_bg bg_pch output_payload output_physical score_payload weight_only soft_scalars local_gamma_payload scalar_payload gamma_payload gamma_wire bg_state_physical dedicated_state_physical peer_state_physical pch_state_physical')
    subset('reduction_stall_breakdown','partner_wait state_not_ready fifo_wait send_wait remote_wait pcontext_wait bcontext_wait gateway_wait page_wait page_allocation_wait port_wait gamma_queue_wait merge_gamma_wait exp_wait bg_wait pch_wait dedicated_wait peer_wait issue_stall state_hold context_wait root_wait norm_wait bg_queue_wait pch_queue_wait')
    subset('reduction_tail_latency','T_first_local_state T_last_local_state T_first_reduction_start T_BG_state_ready T_PCH_state_ready T_final_output Reduction_Tail T_local_only Incremental_Reduction_Overhead Reduction_Overhead_Ratio local_shift red_qk red_pv other_bank_overlap transfer_pu gamma_transfer exposed_bg exposed_pch exposed_norm')
    save('shared_merge_interference',dataset('bank_fma_sensitivity')+dataset('stream_priority'))
    iso=[]
    for k in ['iso_arithmetic','iso_exact']:
        limit=32+v['iso_lanes'] if k=='iso_arithmetic' else v['exact_budget']
        for r in dataset(k):
            assert r['total_fma']<=limit and (k!='iso_exact' or r['total_fma']==limit)
            iso.append(dict(budget=limit,id=r['id'],design=r['design'],total=r['total_fma'],
                spare=limit-r['total_fma'],bank=r['bank_fma'],bg=r['bg_fma'],pch=r['pch_fma'],cycles=r['T_coupled']))
    save('iso_fp32',iso)
    save('iso_communication',[dict(basis=b,**r) for b in ('same_total','same_width','same_links')
         for r in dataset('bg_bus_sensitivity' if b!='same_links' else 'selection_grid')
         if (b=='same_total' and r['bg_total_bits']==512 or b=='same_width' and r['bus']==128 or
             b=='same_links' and r['bus']==128 and r['participants']==16 and r['group']==8)])
    buffers=[]
    for budget,design in product(v['budgets'],v['architectures']):
        pool=[r for r in dataset('iso_buffer_grid') if r['design']==design]
        legal=[r for r in pool if r['additional_B']<=budget]
        row=dict(design=design,budget=budget,feasible=bool(legal),min_B=min(r['additional_B'] for r in pool))
        if legal:
            best=min(legal,key=lambda r:r['T_coupled'])
            row.update({k:best[k] for k in ('id','additional_B','fifo','T_coupled')})
        buffers.append(row)
    save('iso_buffer',buffers)
    pareto_ids=set()
    for k in ['iso_buffer_grid','iso_arithmetic','iso_exact','srnu_lane_sensitivity','state_buffer_sensitivity',
              'bg_bus_sensitivity','pch_bus_sensitivity','reduction_topology','candidate_validation','selection_grid','tuned_lanes']:
        pareto_ids.update(axes[k])
    pts=[r for i,r in rows.items() if i in pareto_ids and r['length']==v['stress_length'] and
        r['group']==8 and r['participants']==16 and r['active']==4]
    assert len({r['macs'] for r in pts})==1
    frontier=[]
    for r in pts:
        dominated=any(t['proxy']<=r['proxy'] and t['T_coupled']<=r['T_coupled'] and
                      (t['proxy'],t['T_coupled'])!=(r['proxy'],r['T_coupled']) for t in pts)
        frontier.append(dict(pareto=not dominated,**r))
    save('pareto',frontier)
    selections=[]
    for b,h,w in product(v['participants'],v['selection_groups'],v['selection_widths']):
        pool=[r for r in dataset('selection_grid') if (r['participants'],r['group'],r['bus'])==(b,h,w)]
        for budget in [0,4,12]:
            legal=[r for r in pool if r['additional_fma']<=budget]
            fastest=min(legal,key=lambda t:t['T_coupled'])
            chosen=min((r for r in legal if r['T_coupled']<=fastest['T_coupled']*(1+v['tolerance'])),
                       key=lambda t:(t['proxy'],t['T_coupled']))
            selections.append(dict(budget_fma=budget,participants=b,group=h,bus=w,design=chosen['design'],
                id=chosen['id'],cycles=chosen['T_coupled'],proxy=chosen['proxy'],fastest=fastest['design'],
                fastest_cycles=fastest['T_coupled'],gap=chosen['T_coupled']/fastest['T_coupled']-1))
    save('architecture_selection',selections)
    sensitivity=[]
    for byte,fma in product(v['area_bytes'],v['area_fma']):
        near=[t for t in pts if t['T_coupled']<=min(r['T_coupled'] for r in pts)*(1+v['tolerance'])]
        best=min(near,key=lambda r:area(s,r,byte,fma)['proxy'])
        sensitivity.append(dict(byte=byte,fma=fma,id=best['id'],design=best['design'],cycles=best['T_coupled'],
                                proxy=area(s,best,byte,fma)['proxy']))
    save('area_choice',sensitivity)
    paired=[]
    for r in dataset('scope_cost'):
        base=next(z for z in dataset('scope_cost') if z['design']==r['design'] and
                  z['participants']==r['participants'] and z['spread']==(r['participants']+3)//4)
        paired.append(dict(id=r['id'],design=r['design'],banks=r['participants'],groups=r['bgs'],
            reference_id=base['id'],delta_total=r['T_coupled']-base['T_coupled'],
            delta_increment=r['Incremental_Reduction_Overhead']-base['Incremental_Reduction_Overhead']))
    save('cross_bg_increment',paired)
    for r in dataset('scope_cost'):
        case=Reduction_Cost(r['participants'],r['spread'],r['group'],'coupled',{}, {},
                            dict(design=r['design'],length=r['length']),spec=s)
        assert all(case['metrics'][k]==r[k] for k in ['T_coupled','T_local_only','tail','id','state_physical'])
    replayed=dataset('state_trace_replay')
    for r in replayed:
        sim=Reduction_Cost(4,1,4,r['arrivals'],{}, {},dict(design=r['design'],length=r['length']),spec=s)
        assert sim['metrics']['T_coupled']==r['T_coupled']
    save('reduction_cost', [r for r in rows.values() if r['level']==3])
    return len(pts)


def publish(s,d,rows,axes):
    from .plots import draw
    from .report import report
    tables(s,d,rows,axes)
    draw(s,d)
    report(s,d)
    counts={}
    for p in sorted(d.rglob('*.csv')):
        with p.open() as f:
            counts[str(p.relative_to(d))]=sum(1 for _ in f)-1
        assert counts[str(p.relative_to(d))]>0,p
    for ext in ('png','svg','csv'):
        assert len(list((d/'figures').glob('*.'+ext)))==22
    return counts
