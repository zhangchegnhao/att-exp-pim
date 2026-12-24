"""PCH resource counts. SRAM accounting uses physical slots, never a token bitmap."""
from types import SimpleNamespace
from att_dram.pipeline.resources import ledger


def inventory(s,opt):
    c=SimpleNamespace(**{**s['pipeline'],**s['default'],**opt})
    c.contexts=1 if c.arch=='A' else 2
    old=ledger(s,c)
    b=int(c.design=='R1')
    p=int(c.design!='R2')
    tree=int(c.design in ('R2','R3'))
    size=(s['pu']['dim']+2)*4
    recv=tree*(1 if c.reuse_page else c.remote)
    channels={'shared':1,'dedicated':2,'peer':4}[c.network]*(1+c.duplex)
    exp=1 if c.gamma_mode=='pch' else 4+p if c.gamma_mode=='dedicated' else 0
    slots=dict(bank_rx=16*recv,bank_tx=16*c.send,bg_tx=4*b*c.send,
        gateways=4*c.fifo,bg_fifo=4*b*c.fifo,bg_contexts=4*b*c.active,
        pch_fifo=c.fifo,pch_contexts=c.pcontexts)
    buffers={k+'_B':n*size for k,n in slots.items()}
    if c.reuse_page:
        buffers['bank_rx_B']=16*recv*8
    buffers.update(tags_B=(sum(slots.values())+16*c.streams*c.active+c.out_slots)*c.tag,
        output_B=c.out_slots*s['pu']['dim']*(2 if c.fp16_out else 4),
        gamma_queue_B=(c.tag+8)*5*c.gamma_slots,
        scalar_first_B=(c.tag+4)*16*recv*int(c.gamma_mode=='early'),
        routes_B=(16+4+1)*c.tag,merge_requests_B=(16*recv+4*b*c.active+c.pcontexts)*c.tag)
    bank_ports=16*(2+2*tree*(not c.reuse_page))
    bg_ports=4*(2+6*b)
    pch_ports=6
    bg_fma=4*b*c.bg_lanes
    pch_fma=p*c.srnu
    mux=16*tree*(c.fma*64+c.state_width*8)+64*(bg_fma+pch_fma)
    arbiters=4*channels+2
    controls=16+4+1+arbiters+4*b+16*tree+4*int(c.tree in ('ready','load'))*tree+int(c.gamma_mode=='early')*4
    data=dict(common_B=4*old['acg_bytes'],bank_B=old['bank_bytes'],softmax_B=old['bg_bytes'],
        running_B=16*old['running'],common_logic=4*old['area_logic'],common_ports=4*old['area_ports'],
        common_exp=4*old['area_exp'],common_bits=4*old['area_bits']-4*old['bg_bus_bits'],
        independent_smu=16*old['independent'],bank_fp16_multipliers=16*old['fp16_mul'],
        bank_fp32_adders=16*old['reduction_add'],bank_accumulators=16,bank_fma=16*c.fma,
        bg_fma=bg_fma,pch_fma=pch_fma,additional_fma=bg_fma+pch_fma,
        total_fma=16*c.fma+bg_fma+pch_fma,additional_exp=exp,comparators=4*b+p,
        bank_extra_ports=bank_ports,bg_extra_ports=bg_ports,pch_extra_ports=pch_ports,
        additional_ports=bank_ports+bg_ports+pch_ports,mux_bits=mux,port_bits=8*c.state_width,
        state_links_per_bg=channels-1-int(c.duplex),links_per_bg=channels,bg_total_bits=c.bus*channels,
        network_bits=4*c.bus*channels+c.pch+c.output_bus,arbiters=arbiters,
        bank_controllers=16,bg_routers=4,pch_controllers=1,control_units=controls,
        reciprocal_units=int(c.norm!='division'),division_units=int(c.norm=='division'),
        norm_multipliers=c.norm_lanes if c.norm=='multiply' else 0,output_converters=c.convert_width if c.fp16_out else 0,
        exp_interfaces=5,state_slots=sum(slots.values()),additional_B=sum(buffers.values()),
        **buffers)
    return data


def area(s,r,byte,fma):
    v=s['matrix']
    parts=dict(bank_common=16+byte*r['common_B']+v['area_control']*(r['independent_smu']+r['common_logic'])+
               v['area_port']*r['common_ports']+v['area_bit']*r['common_bits']+fma*r['bank_fma'],
        reduction_arithmetic=fma*r['additional_fma']+v['area_mul']*(r['norm_multipliers']+r['output_converters']),
        state_buffer=byte*r['additional_B']+v['area_port']*r['additional_ports'],
        EXP=v['area_exp']*(r['additional_exp']+r['common_exp']),
        reciprocal=v['area_scalar']*(r['reciprocal_units']+r['division_units']),
        interconnect=v['area_bit']*(r['network_bits']+r['mux_bits']),
        controller=v['area_control']*(r['control_units']+r['comparators']+r['exp_interfaces']))
    return dict(byte_cost=byte,fma_cost=fma,**parts,proxy=sum(parts.values()))
