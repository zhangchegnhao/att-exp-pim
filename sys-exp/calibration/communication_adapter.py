"""Finite reserve-at-submit FIFO, in ps. Architectural diagnostic, never an endpoint measurement."""
from collections import defaultdict
class CommunicationAdapter:
    def __init__(self,registry,params):
        self.banks=registry['banks']
        if params.get('grade')!='SENSITIVITY_ONLY' or len(self.banks)!=6144:raise ValueError('scope')
        for k in 'tCK_ps nBL service_multiplier setup_ck completion_ck sync_ck gpu_depth channel_depth endpoint_B'.split():
            if type(params.get(k))!=int or params[k]<=0:raise ValueError(k)
        self.config=dict(params);self.now=0;self.free=defaultdict(int);self.pending={};self.issued=set()
    def resolve_stack_address(self,address):
        if type(address)!=int or not 0<=address<6<<34 or address%32:raise ValueError('address')
        b=self.banks[address>>24]
        if address-b['base']>=b['limit_offset']['reference']:raise ValueError('hole')
        return dict(b,address=address,local_address=address%(1<<34))
    def can_accept_transfer(self,path,address,size):
        r=self.resolve_stack_address(address);cfg=self.config
        if path not in ('A','B','C','D','E'):raise ValueError('unavailable path')
        if type(size)!=int or size<=0:raise ValueError('size')
        if r['kind']!=dict(A='Normal',B='ATT',C='ATT',D='EXP',E='EXP')[path]:raise ValueError('wrong endpoint')
        if path=='A' and address-r['base']+size>r['limit_offset']['reference']:raise ValueError('split normal fragment')
        if path!='A' and size>cfg['endpoint_B']:raise ValueError('split endpoint payload')
        return len(self.pending)<cfg['gpu_depth'] and sum(x['controller']==r['controller_id'] for x in self.pending.values())<cfg['channel_depth']
    def submit_transfer(self,uid,path,address,size,meta_B,direction=None):
        if uid in self.issued:raise ValueError('duplicate')
        if type(meta_B)!=int or not 0<meta_B<=32:raise ValueError('metadata')
        if not self.can_accept_transfer(path,address,size):raise BufferError('backpressure')
        expected=dict(B='to_stack',C='to_gpu',D='to_stack',E='to_gpu')
        direction=direction or expected.get(path)
        if direction not in ('to_stack','to_gpu') or (path!='A' and direction!=expected[path]):raise ValueError('direction')
        r=self.resolve_stack_address(address);cfg=self.config
        fields=['controller_id','command_bus_id','data_bus_id','tsv_group_id']
        resources=['GPU.shared',*(r[k] for k in fields),f"S{r['stack_id']}.base",f"S{r['stack_id']}.slice{r['slice_id']}.staging"]
        t=cfg['tCK_ps'];burst=t*cfg['nBL']*cfg['service_multiplier']
        pad=(-size)%32;wire=size+pad+32
        start=max([self.now]+[self.free[k] for k in resources])
        service=dict(setup_ps=t*cfg['setup_ck'],transfer_ps=wire//32*burst,completion_ps=t*cfg['completion_ck'],sync_ps=t*cfg['sync_ck'])
        finish=start+sum(service.values())
        for k in resources:self.free[k]=finish
        rec=dict(uid=uid,path=path,direction=direction,stack=r['stack_id'],controller=r['controller_id'],address=address,resources=resources,logical_B=size,meta_B=meta_B,pad_B=pad+32-meta_B,wire_B=wire,arrival_ps=self.now,start_ps=start,queue_ps=start-self.now,**service,finish_ps=finish,scope='SENSITIVITY_ONLY')
        self.pending[uid]=rec;self.issued.add(uid)
        return finish
    def advance_system_time(self,ps):
        if type(ps)!=int or ps<self.now:raise ValueError('clock')
        self.now=ps
    def poll_completed_transfers(self):
        ready=[k for k,r in self.pending.items() if r['finish_ps']<=self.now]
        return [self.pending.pop(k) for k in ready]
