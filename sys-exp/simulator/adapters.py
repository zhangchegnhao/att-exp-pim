"""Local replay adapters. Addresses identify logical endpoints, never physical dies."""
from dataclasses import dataclass, asdict
from collections import Counter
from att_dram.integrated.final import InitializeAttDRAM, AttDRAMWorkload
from experiments.run_phase_b import simulate
from io_utils import A

@dataclass(frozen=True)
class Attention:
    request_id:int
    layer_id:int
    token_step:int
    attention_type:str
    num_query_heads:int
    num_kv_heads:int
    head_dim:int
    context_length:int
    query_address:str
    kv_cache_address:str
    target_die_ids:tuple
    output_address:str

@dataclass(frozen=True)
class Expert:
    request_ids:tuple
    layer_id:int
    token_step:int
    expert_id:int
    token_count:int
    input_address:tuple
    weight_mapping:dict
    target_die_ids:tuple
    output_address:tuple

def result(task,duration,read,write,resources,address):
    return dict(task_id=task,status='LOCAL_ONLY',start_time=0,finish_time=duration,time_unit='ns',
                compute_cycles=None,memory_cycles=None,internal_read_bytes=read,internal_write_bytes=write,
                external_read_bytes=None,external_write_bytes=None,resource_usage=resources,output_address=address)

class ATTAdapter:
    def __init__(self,cmd):
        w=AttDRAMWorkload(cmd.num_query_heads,cmd.num_kv_heads,cmd.context_length,
              dim=cmd.head_dim,layer=cmd.layer_id,request=cmd.request_id,step=cmd.token_step)
        if w.kind!=cmd.attention_type or cmd.target_die_ids!=('logical:ATT',):
            raise ValueError('ATT_MODE_OR_TARGET')
        if not all((cmd.query_address,cmd.kv_cache_address,cmd.output_address)):
            raise ValueError('ATT_ADDRESS')
        self.cmd=cmd
        self.device=InitializeAttDRAM(w,A)
        self.plan=None

    def allocate(self):
        self.plan=self.device.AllocateKVCache()
        return self.plan

    def append(self):
        if self.plan is None: raise ValueError('KV_UNALLOCATED')
        visible=self.device.AppendKV()
        self.plan=self.device.plan
        return visible

    def execute(self,numeric=None):
        if self.plan is None:raise ValueError('KV_UNALLOCATED')
        z=self.device.ExecuteAttention(numeric)
        raw=self.device.ExportPerformanceResult()
        req=raw['requirements']
        ns=z['step_cycles']*1000/req['clock_MHz']
        out=result('ATT_EXEC',ns,z.get('read_total',z['read_bytes']),z['write_bytes'],raw['resources'],self.cmd.output_address)
        out.update(total_cycles=z['step_cycles'],context_length=self.device.w.length,token_step=self.device.w.step,
                   includes_append=bool(z['append']))
        return out,raw

    def release(self,final=False):
        drain=self.device.ReleaseContext(drain=final)
        if final:self.plan=None
        return drain

class EXPAdapter:
    def __init__(self,params,table,frequency_ghz):
        if frequency_ghz!=1:raise ValueError('unsupported V4 clock')
        self.p,self.table,self.ghz=params,table,frequency_ghz

    def execute(self,commands,jobs):
        expected=Counter()
        addresses={}
        tokens=set()
        for cmd in commands:
            key=cmd.layer_id,cmd.expert_id
            if cmd.target_die_ids!=('logical:EXP',) or key not in self.table.rows or self.table.rows[key]!=cmd.weight_mapping:
                raise ValueError('EXPERT_MAPPING')
            if cmd.token_count<=0 or not all(len(x)==cmd.token_count for x in [cmd.request_ids,cmd.input_address,cmd.output_address]):
                raise ValueError('TOKEN_COUNT')
            for req,src,dst in zip(cmd.request_ids,cmd.input_address,cmd.output_address):
                ident=(*key,req)
                if ident in tokens or not dst or dst in addresses.values():raise ValueError('DUPLICATE_RESULT')
                tokens.add(ident)
                expected[(*ident,src)]+=1
                addresses[ident]=dst
        if expected!=Counter((j['layer_id'],j['expert_id'],j['token_id'],j['input_id']) for j in jobs):
            raise ValueError('ROUTE_MISMATCH')
        world,stats=simulate(self.p,self.table,jobs)
        # Host wall time and process RSS have no simulated-time meaning.
        for k in ('wall_s','peak_RSS_KiB'):stats.pop(k)
        records=sorted(world.records,key=lambda r:r['task_id'])
        returned=[(r['layer_id'],r['expert_id'],r['token_id']) for r in records]
        if Counter(returned)!=Counter(list(tokens)):raise ValueError('OUTPUT_MISMATCH')
        end=max(r['end'] for r in records)
        out=result('EXP_EXEC',end/self.ghz,stats['physical_weight_payload_bytes'],None,
                   dict(groups=self.table.groups,mac_busy_cycles=stats['mac_busy_cycles']),[addresses[k] for k in returned])
        out.update(total_cycles=end,scope='arrival origin through last response, incl. local IO if preloaded=false')
        return out,dict(records=records,stats=stats,links=world.fabric.trace)
