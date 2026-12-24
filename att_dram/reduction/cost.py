"""Event-based reduction cost interface for a single logical PCH."""
import json
import yaml
from att_dram.memory.settings import BASE
from .campaign import assemble,control,identifier,run_point
from .resources import inventory


def configuration(path=BASE/'configs/reduction_validation.yaml'):
    s=yaml.safe_load(path.read_text())
    old=json.loads((BASE/'results'/s['previous'][3]/'resolved_config.json').read_text())
    s.update(memory=old['memory'],pu=old['pu'],pipeline=old['default'])
    return s


def Reduction_Cost(participating_banks,participating_BGs,active_heads,state_arrival_pattern,
                   communication_scope,buffer_budget,merge_resources,*,spec=None):
    """Return a measured point, per-request and per-head timings, and resources.

    active_heads is the total query count in a single KV group. Set active in
    merge_resources for a T4 or T8 batch. 'coupled' runs PU+memory twice.
    For externally supplied cycles use one entry per bank (L1) or a bank-major
    vector with one entry per (bank,head) (L2). This form is open-loop only.
    """
    s=spec or configuration()
    n,g,h=participating_banks,participating_BGs,active_heads
    if not 1<=g<=min(4,n) or n>4*g or h<1:
        raise ValueError('invalid bank, BG or head count')
    params=dict(s['default'],participants=n,spread=g,group=h,active=min(4,h))
    for mapping,fields in [(communication_scope,'bus pch network duplex arb link output_bus'),
            (buffer_budget,'remote send fifo pcontexts out_slots reuse_page gamma_slots'),
            (merge_resources,'active design tree root priority start_rule arch fma srnu bg_lanes gamma_mode norm length layout streams pattern gap')]:
        if set(mapping)-set(fields.split()):
            raise ValueError(set(mapping)-set(fields.split()))
        params.update(mapping)
    if any(params[k]<=0 for k in ('remote','send','fifo','pcontexts','out_slots','gamma_slots','active',
                                'fma','srnu','bg_lanes','streams','length','link')):
        raise ValueError('positive resources required')
    if any(params[k]<8 or params[k]%8 for k in ('bus','pch','output_bus')):
        raise ValueError('need integral byte-wide links')
    allowed=dict(network=['shared','dedicated','peer'],tree=s['matrix']['topologies'],arch=['A','D'],
                 design=s['matrix']['architectures'],gamma_mode=s['matrix']['gamma_modes'],
                 layout=['D','E'],root=['fixed','rotate'],priority=s['matrix']['priorities'],
                 start_rule=['barrier','eager'],arb=s['matrix']['arbitration'],norm=['multiply','division','fma'],
                 pattern=s['matrix']['patterns'])
    if any(params[k] not in v for k,v in allowed.items()) or params['norm']=='fma' and params['design']=='R2':
        raise ValueError('unsupported hardware combination')
    if params['length']<=s['pipeline']['block']*(n-1) or params['active']>8 or h%min(h,params['active']):
        raise ValueError('need at least one block per bank and whole active batches')
    if state_arrival_pattern!='coupled':
        a=list(state_arrival_pattern)
        if len(a) not in (n,n*h) or min(a)<0 or params['streams']!=1 or not all(isinstance(x,int) for x in a):
            raise ValueError('invalid arrivals')
        params.update(arrivals=a,level=1 if len(a)==n else 2)
    i=identifier(params)
    results={i:run_point(s,params)}
    links={}
    if params['level']==3:
        ctrl=control(params,s)
        links[i]=identifier(ctrl)
        results[links[i]]=run_point(s,ctrl)
    rows,requests,heads,_=assemble({i:params},results,links)
    return dict(metrics=rows[i],requests=requests,heads=heads,resources=inventory(s,params))
