"""Design-time capacity is charged even when runtime issues fewer heads."""
from types import SimpleNamespace
from att_dram.pipeline.resources import ledger
from att_dram.reduction.resources import inventory,area
from .policy import phase4


def hardware(s,w,p,hw):
    spec=dict(s,pu=dict(s['pu'],dim=w.dim))
    opt={k:hw[k] for k in ['fifo','pcontexts','remote','gather','slots','pch']}
    opt.update(active=hw['max_heads'],streams=hw['stream_limit'],contexts=1,arch='A',
               design='R3' if hw['dual_reduction'] else hw['design'],
               layout='D' if hw['dual_layout'] else hw['layout'])
    old=ledger(spec,SimpleNamespace(**{**s['pipeline'],**s['default'],**opt}))
    new=inventory(spec,opt)
    dual=hw['dual_layout']
    overhead=16*(hw['gather'] if dual else 0)
    ports=(32 if dual else 0)+int(hw['dual_reduction'])*4
    new['additional_B']+=overhead
    new['additional_ports']+=ports
    new['control_units']+=16*int(dual)+4*int(hw['dual_reduction'])
    new['network_bits']+=hw['control_Bpc']*8+(16//{'S0':16,'S1':4,'S2':1}[hw['supply']])*hw['link']*8
    desc=hw['group_B']*len(p.groups)
    mapping=hw['extent_B']*len(p.extents)
    assign=sum(len(x) for x in p.groups)
    sched=hw['schedule_B']*w.batch+16*hw['bank_B']
    meta=desc+mapping+assign+sched
    if meta>hw['controller_budget_B']:raise ValueError('mapping SRAM')
    new['additional_B']+=hw['controller_budget_B']+hw['migration_B']
    physical=old['bank_bytes']+overhead//16
    record=dict(**new,**{k:old[k] for k in ('query_rf','weight_rf','scores','scalars','outputs','running',
        'accum','context_tags','vtb','vtb_tags','latch','score_ports','weight_ports','state_ports','exp_lanes')},
        gather_sram=hw['gather'] if dual or hw['layout']=='E' else 0,physical_bank=physical,
        physical_contexts=hw['max_heads'],dots=hw['max_heads']*s['pu']['dots'],meta_B=meta,
        map_B=mapping,group_desc_B=desc,assignment_B=assign,scheduler_B=sched,
        migrate_buffer_B=hw['migration_B'],map_capacity_B=hw['controller_budget_B'],
        allocated_B=w.dim*128*len(p.extents),padding_B=w.dim*128*len(p.extents)-w.logical,
        storage_eff=w.logical/(w.dim*128*len(p.extents)),row_fragment_B=0,
        hw_storage_B=new['common_B']+new['additional_B'])
    weights=phase4()['matrix']
    for i,byte in enumerate(s['matrix']['metadata_costs']):
        record['proxy'+str(i)]=area(phase4(),new,byte,weights['area_fma'][1])['proxy']
    return record
