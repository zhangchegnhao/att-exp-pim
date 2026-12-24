from att_dram.microarchitecture.model import ceil,Mode,HW
from att_dram.microarchitecture.resources import resources
from dataclasses import replace


def ledger(s,c):
    h=replace(HW(**s['pu']),block=c.block)
    old=resources(h,Mode('temporal',c.active))
    r,d,b,u=c.active,h.dim,c.block,c.contexts
    independent=c.arch in 'CD'
    # Physical bytes per bank. Weight RF and partial outputs alias their pages.
    bank=dict(query_rf=old['query_bits']//8,weight_rf=u*r*b*2,
        scores=u*r*b*4,scalars=u*r*8,outputs=u*r*d*4,
        running=c.streams*r*(d+2)*4,accum=old['acc_bits']//8,
        latch=old['latch_bits']//8,pu_queues=old['queue_bits']//8,
        context_tags=u*r*c.tag_bytes,vtb_tags=c.slots*s['memory']['tag_bytes'] if c.layout=='D' else 0,
        gamma_registers=u*r*c.gamma_bytes,controller=ceil(old['controller_bits'],8),
        gather_sram=c.gather if c.layout=='E' else 0,vtb=c.slots*h.tile*d*2 if c.layout=='D' else 0)
    bg=dict(input_buffer=c.io_pages*b*4,weight_buffer=c.io_pages*b*2,
        state_buffer=c.io_pages*8,request_buffer=c.queue*c.tag_bytes,
        active_tags=c.io_pages*c.tag_bytes,gamma_queue=4*(c.tag_bytes+c.gamma_bytes) if c.gamma!='local' else 0)
    logical=r*(2*d+4*(d+2)*c.streams+u*(6*b+8+4*d))
    allbytes=sum(bank.values())*4+sum(bg.values())
    local=c.gamma=='local'
    return dict(**bank,**bg,logical_context=logical,bank_bytes=sum(bank.values()),
        bg_bytes=sum(bg.values()),acg_bytes=allbytes,fp16_mul=h.lanes,reduction_add=h.lanes-1,
        fp32_acc=1,fp32_fma=c.fma,comparator=1,local_exp=int(local),mux_bits=c.fma*64,
        pu_controller_bits=old['controller_bits'],merge_control=1,independent=int(independent),
        score_ports=2,weight_ports=2,state_ports=3,output_access=c.output_ports,
        data_ports=c.gather_ports if c.layout=='E' else 2,
        max_width=c.reduction,sub_width=c.sub,sum_width=c.reduction,exp_lanes=c.exp,
        bg_bus_bits=c.bus*(1+c.duplex),arbiters=1+int(c.duplex),bg_controller=1,
        area_fma=c.fma*4,area_exp=c.exp+int(local)*4,area_ports=4*(9+c.output_ports+
        (c.gather_ports if c.layout=='E' else 2)),area_bits=c.bus*(1+c.duplex)+4*(64*c.fma+
        8*(c.context_width+c.state_width)),area_logic=2*c.reduction+c.sub+c.convert+
        4*(2+int(c.schedule=='ready'))+int(c.arbitration in ('ready','pressure')))


def cost(s,row,byte,control):
    v=s['matrix']
    return (4+byte*row['acg_bytes']+control*4*row['independent']+
            sum(v['cost_'+k]*row['area_'+q] for k,q in
                [('fma','fma'),('exp','exp'),('port','ports'),('width','bits'),('logic','logic')]))
