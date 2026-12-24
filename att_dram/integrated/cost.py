"""Dimensionless sensitivity models, no technology-specific area or energy claims."""
from types import SimpleNamespace
from collections import Counter
from att_dram.pipeline.resources import ledger
from att_dram.reduction.resources import inventory
from .model import config,ceil,hardware

def resources(h,dim=128,lanes=16,reserve=0):
    s=config()
    spec=dict(s,pu=dict(s['pu'],dim=dim,lanes=lanes))
    opt={k:h[k] for k in ('arch','layout','slots','gather','fma','norm','bus','exp','queue','srnu','fifo','pch','remote','pcontexts','design')}
    opt.update(active=h['max_heads'],streams=h['stream_limit'],contexts=1 if h['arch']=='A' else 2)
    c=SimpleNamespace(**{**s['pipeline'],**s['default'],**opt})
    bank=ledger(spec,c)
    state=inventory(spec,opt)
    central=h['central']
    if central:
        state['tags_B']-=16*c.streams*c.active*c.tag
        bank['running']=bank['gamma_registers']=0
    data=[]
    def put(level,component,category,qty,width,storage=0,rd=0,wr=0,unit='items',scope=None):
        if not qty:return
        copies={'bank':16,'bg':4,'pch':1}[level]
        data.append(dict(component=component,category=category,level=level,copies=copies,
            quantity=qty,unit=unit,width_bits=width,bytes_each=storage,storage_B=storage*copies,
            read_ports=rd,write_ports=wr,scope=scope or level,ports_total=(rd+wr)*copies,
            area_source='ATT-04 weights + 06 logical inventory',energy_source='event counters + 06 activity equations',
            evidence='D'))
    def mem(level,name,kind,size,width=256,rd=1,wr=1):
        if size:put(level,name,kind,1,width,size,rd,wr,'buffer')
    put('bank','FP16 multiplier','PU',lanes,16)
    put('bank','FP32 tree adder','PU',lanes-1,32)
    put('bank','FP32 accumulator','PU',1,32)
    put('bank','independent dot slots','PU',4*c.active,32,unit='logical slots in accum')
    if not central:
        put('bank','local FP32 FMA','Merge',c.fma,32)
        put('bank','merge comparator','Merge',1,32)
        put('bank','merge mux','Merge',1,64*c.fma)
        put('bank','independent SMU sequencer','Controller',int(c.arch=='D'),1)
    for k in 'query_rf weight_rf scores scalars outputs running accum latch pu_queues context_tags vtb_tags gamma_registers controller vtb gather_sram'.split():
        kind='KV buffer' if k in ['vtb','vtb_tags','gather_sram'] else 'Controller' if k in ('controller','context_tags') else 'RF'
        width={'scores':128,'outputs':128,'weight_rf':128,'accum':32,'gamma_registers':32,
            'scalars':64,'controller':32,'context_tags':256,'vtb_tags':192}.get(k,256)
        mem('bank',k,kind,bank[k],width,4 if k=='accum' else 2 if k=='running' else 1,4 if k=='accum' else 1)
    bank_B=sum(r['bytes_each'] for r in data)
    for k in 'input_buffer weight_buffer state_buffer request_buffer active_tags gamma_queue'.split():
        mem('bg',k,'Softmax',bank[k],128)
    for k,q in [('MAX',c.reduction),('SUM',c.reduction),('SUB',c.sub),('EXP',c.exp),('FP16 convert',c.convert)]:
        put('bg',k,'Softmax',q,32)
    put('bg','softmax controller','Controller',1,1)
    put('bg','state router','Controller',1,c.bus)
    put('bg','hierarchical FMA','Merge',state['bg_fma']//4,32)
    put('pch','SRNU FMA','SRNU',c.srnu,32)
    put('pch','reciprocal','SRNU',1,32)
    put('pch','normalization multiplier','SRNU',state['norm_multipliers'],32)
    put('pch','reduction comparators','SRNU',state['comparators'],32)
    put('pch','arbiters','Controller',state['arbiters'],1)
    put('pch','mapping controller','Controller',1,32)
    for k in ('bank_rx_B','bank_tx_B','bg_tx_B','gateways_B','bg_fifo_B','bg_contexts_B','pch_fifo_B','pch_contexts_B',
              'tags_B','output_B','gamma_queue_B','scalar_first_B','routes_B','merge_requests_B'):
        level='bank' if k.startswith('bank') else 'bg' if k.startswith(('bg','gateways')) else 'pch'
        copies={'bank':16,'bg':4,'pch':1}[level]
        mem(level,k,'Controller' if k in ('routes_B','tags_B','merge_requests_B') else 'State',state[k]//copies)
    mem('pch','descriptor table','Controller',h['controller_budget_B'],8*h['control_Bpc'])
    mem('pch','migration staging','Controller',h['migration_B'],256)
    mem('pch','reserved unused buffer','RF',reserve,256,0,0)
    ports={'S0':1,'S1':4,'S2':16}[h['supply']]
    put('pch','return port controllers','Controller',ports,1,rd=ports,wr=ports)
    for level,label,n,width in [('bank','operand',1,256),('bank','context',1,128),('bank','state',1,256),
            ('bg','shared BG',1,c.bus),('pch','state uplink',1,c.pch),('pch','output',1,c.output_bus),
            ('pch','query unicast',1,8*h['query_Bpc']),('pch','control',1,8*h['control_Bpc']),
            ('pch','return',ports,8*h['link']),('pch','routing mux',1,state['mux_bits'])]:
        put(level,label,'Interconnect',n,width)
    size=sum(r['storage_B'] for r in data)
    if not central:
        assert size==state['common_B']+state['additional_B']+h['controller_budget_B']+h['migration_B']+reserve
        assert bank_B==bank['bank_bytes']
    return dict(bank_B=bank_B,hw_storage_B=size,bank_total_B=bank_B+(state['bank_tx_B']+state['bank_rx_B'])//16,
        bg_B=bank['bg_bytes'],running=bank['running'],query_rf=bank['query_rf'],scores=bank['scores'],
        weight_rf=bank['weight_rf'],outputs=bank['outputs'],scalars=bank['scalars'],accum=bank['accum'],tags=bank['context_tags'],
        dots=4*c.active,vtb=bank['vtb'],gather_sram=bank['gather_sram'],tx=state['bank_tx_B'],
        fifo_B=state['pch_fifo_B'],pcontext_B=state['pch_contexts_B'],fp32_bank_fma=0 if central else 16*c.fma,
        bg_fma=state['bg_fma'],fp16_lanes=16*lanes,ports=sum(r['ports_total'] for r in data),
        network_bits=sum(r['copies']*r['quantity']*r['width_bits'] for r in data if r['category']=='Interconnect'),
        reserved=reserve,return_ports=ports,**area(data)),data

def area(rows,byte=.0001):
    v=config()
    from att_dram.mapping.policy import phase4
    x=phase4()['matrix']
    p=Counter()
    for r in rows:
        k=r['component']
        cat=r['category']
        count=r['copies']*r['quantity']
        a=r['storage_B']*byte+r['ports_total']*x['area_port']
        if cat=='Interconnect':a+=count*r['width_bits']*x['area_bit']
        elif k=='FP16 multiplier':a+=count/32
        elif k in ('FP32 accumulator','FP32 tree adder'):a+=count/32
        elif 'FMA' in k:a+=count*x['area_fma'][1]
        elif k=='EXP':a+=count*x['area_exp']
        elif k=='reciprocal':a+=count*x['area_scalar']
        elif k=='normalization multiplier':a+=count*x['area_mul']
        elif k=='merge mux':a+=count*r['width_bits']*x['area_bit']
        elif r['unit']=='items':a+=count*x['area_control']
        p[cat]+=a
    return dict(area_proxy=sum(p.values()),**{'area_'+k.replace(' ','_'):v for k,v in p.items()})

def activity(z,w,h):
    # Active lanes enabled by valid operands. One FP32 accumulation per dot issue.
    n=z['macs']//(2*w.dim)
    mac=z['macs']
    m=z['local_merges']+z['bg_merges']+z['pch_merges']
    rd=z.get('read_total',z['read_bytes'])
    wr=z.get('write_bytes',0)
    command={k:z.get('step_'+k,z[k]) for k in ('RD','WR','ACT','PRE','REFab')}
    assert command['RD']*32==rd and command['WR']*32==wr
    fields=dict(**command,background_cycles=z.get('step_cycles',z['cycles']),
        array_bits=(rd+wr)*8,fp16_mul=mac,fp32_tree_add=z['issue_cycles']*15,acc_update=z['issue_cycles'],
        fma=z['local_fma_ops']+z['bank_ops']+z['pch_ops']+z['bg_ops'],
        maximum=n-z['state_count']-z['local_merges']+m,sub=n+m,sum_ops=n,
        exp_ops=n+z['cross_exp']+z['local_merges'],convert=n,reciprocal=z['rec_ops'],norm_mul=z['mul_ops'],
        query_rf_read=2*n*w.dim,query_rf_write=z['query_B'],weight_rf_read=2*n*w.dim,
        weight_rf_write=2*n,vtb_read=z['vtb_bypass']+z.get('vtb_read_bytes',0),
        vtb_write=z.get('vtb_write_bytes',0),gather_read=z['gather_read'],gather_write=z['gather_write'],
        score_buffer=8*n,state_local=z['state_read']+z['state_write'],
        output_buffer=2*z['output_physical']+4*w.dim*(z['local_merges']+z['state_count'])+z['partial_write']+z['partial_read'],
        state_ports=z['state_port_bytes'],bg_bits=z['bg_busy']*h['bus'],pch_bits=z['pch_busy']*h['pch'],
        query_bits=z['query_B']*8,output_bits=z['output_physical']*8,
        descriptor_bits=z.get('update_B',0)*8,bank_path_bits=z['issue_cycles']*256,
        command_events=sum(command.values()),issued=z['issue_cycles'])
    return fields

def proxy(a,dram_weight=1):
    # Unitless. Column commands exclude data wire and background.
    dram=dram_weight*(12*a['ACT']+6*a['PRE']+4*a['RD']+4*a['WR']+96*a['REFab']+.005*a['array_bits'])
    compute=.02*a['fp16_mul']+.03*(a['fp32_tree_add']+a['acc_update'])+.08*a['fma']+.15*a['exp_ops']+.2*a['reciprocal']
    compute+=.02*sum(a[k] for k in ('maximum','sub','sum_ops','convert','norm_mul'))
    buf=.004*sum(a[k] for k in 'query_rf_read query_rf_write weight_rf_read weight_rf_write vtb_read vtb_write gather_read gather_write score_buffer state_local output_buffer state_ports'.split())
    network=.001*sum(a[k] for k in 'bg_bits pch_bits query_bits output_bits descriptor_bits bank_path_bits'.split())
    ctrl=.02*(a['command_events']+a['issued'])
    bg=.05*a['background_cycles']
    total=dram+compute+buf+network+ctrl+bg
    return dict(dram=dram,compute=compute,buffer=buf,communication=network,control=ctrl,background=bg,
                energy_proxy=total,edp_proxy=total*a['background_cycles'],dram_weight=dram_weight,evidence='D')

def energy(z,w,h):
    return proxy(activity(z,w,h))
