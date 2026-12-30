import ctypes as C,os,json,yaml,csv,hashlib,time,resource
from collections import Counter
from pathlib import Path
from native import dump,read,table,lines,ceil,D,T
from att_dram.integrated.model import config,hardware
from expert_sim.memory.local_streaming_backend import PARAM
from resources import fixture
Y=Path(os.environ['Y']);OLD=Path(os.environ['OLD']);R=Path(os.environ['R'])
cfg=yaml.safe_load((Y/'topology.yaml').read_text())
ty=['NORMAL_DRAM','ATT_DRAM','EXP_DRAM']
ports=['NORMAL_MEMORY_PORT','ATT_PIM_MEMORY_PORT','EXP_PIM_MEMORY_PORT']
def route(slice_id):return cfg['slices'][slice_id//32][slice_id%4]
def owner(s):return ty.index(cfg['die_types'][route(s)])
def decode(a):
    if not 0<=a<2**34 or a%32:raise ValueError('illegal address')
    s=a>>28;ch=s//4;p=s//2%2;r=s%2;g=a>>26&3;b=a>>24&3
    h=f"S{cfg['stack_id']}.C{ch}";pc=h+f'.P{p}';sl=pc+f'.R{r}';bank=sl+f'.G{g}.B{b}'
    return dict(stack_id=cfg['stack_id'],die_id=route(s),die_type=ty[owner(s)],channel_id=ch,pseudo_channel_id=p,rank_id=r,
        bank_group_id=g,bank_id=b,bank_uid=bank,controller_id=h+'.CTRL',command_bus_id=h+'.CA',data_bus_id=pc+'.DQ',tsv_group_id=pc+'.TSV',
        local_pim_port_id=['N/A',sl+'.S0',bank+'.L32'][owner(s)],row=(a>>10)&16383,column=a>>5&31)
def getcsv(path):
    with (D/path).open() as f:return list(csv.DictReader(f))
def jsonl(path,records):
    with (D/path).open('a') as f:
        for r in records:f.write(json.dumps(r,separators=(',',':'))+'\n')
def yml(name,obj):(D/name).write_text(yaml.safe_dump(obj,sort_keys=False,allow_unicode=True))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
P,placement=fixture()
M=config()['memory'];H=hardware()
fields='uid port address wr generated_ps accepted_ps issue_ps start_ps end_ps visible_ps version bank tag arbitration_ps valid_B'.split()
metrics='ACT PRE RD WR internal_access refresh accepted rejected completed queue_to_issue_ps command_busy_ps external_busy_ps local_busy_ps conflicts arbitration_ps logical_read_B logical_write_B physical_read_B physical_write_B external_B internal_B peak_per_channel refresh_block_channel_ticks'.split()
L=C.c_longlong;I=C.c_int
lib=C.CDLL(str(T/'bridge/ramulator_bridge/libdie.so'))
lib.device.restype=C.c_void_p
lib.submit.argtypes=[I,L,I,L,I,I];lib.advance_to.argtypes=[L];lib.clock_ps.restype=L
lib.receive.argtypes=[L,C.POINTER(L)]
lib.version.argtypes=[L];lib.version.restype=L
lib.exp_attach.argtypes=[L,L];lib.counters.argtypes=[C.POINTER(L)]
lib.timing.argtypes=[C.c_void_p,C.c_char_p]
class Domain:
    # One active instance per process, recreated only at independent test boundaries.
    def __init__(self,name,top='candidate',log=False,depth=None,slow_att=False,slow_exp=False):
        self.name=name;self.base=[i<<28 for i in cfg['fixture_slice_ids'][top]]
        self.depth=depth or cfg['controller_outstanding']
        self.log=D/'logs'/(name+'.csv')
        assert [owner(a>>28) for a in self.base]==[0,1,2]
        opts=[self.depth,M['pu_ps'],PARAM['pu_ps'],H['link']//(2 if slow_att else 1),P['rate'],P['active'],1 if slow_exp else P['active']]
        lib.setup_domain(bytes(R/'attacc_bank.yaml'),(I*64)(*map(owner,range(64))),(I*7)(*opts),bytes(self.log) if log else b'')
        self.handle=lib.device(b'')
        self.times={k:lib.timing(self.handle,k.encode()) for k in 'tCK_ps nRCDRD nRCDWR nBL nCWL nWR nCL nRP nRFC nREFI nRAS nRC'.split()}
        self.ck=self.times['tCK_ps']
        assert all(M[k]==v for k,v in self.times.items()) and self.ck==PARAM['dram_ps']
    @property
    def now(self):return lib.clock_ps()
    def advance(self,t):
        if t<self.now:raise ValueError('clock rewind')
        lib.advance_to(t)
    def stats(self):
        a=(L*len(metrics))();lib.counters(a);s=dict(zip(metrics,a))
        return dict(**s,pending=s['accepted']-s['completed'],bank_busy_ps='N/A')
    def drain(self):
        s=self.stats();assert s['pending']==0 and s['accepted']==s['RD']+s['WR']+s['internal_access']
        assert s['external_B']==32*(s['RD']+s['WR']) and s['internal_B']==32*s['internal_access']
        return s
    def recv(self,uid):
        r=(L*len(fields))()
        if not lib.receive(uid,r):return None
        x=dict(zip(fields,r))
        assert x['generated_ps']<=x['accepted_ps']<x['issue_ps']<=x['start_ps']<x['end_ps']<=x['visible_ps']<=self.now
        assert x['bank']==x['address']>>24 and not lib.receive(uid,r)
        return x
    def batch(self,ops,at=None):
        # ops are (port, absolute address, write, valid bytes)
        if at is None:at=self.now
        self.advance(max(at,self.now))
        live={};out={};i=0;end=self.now+1000000*self.ck
        while len(out)<len(ops):
            while i<len(ops):
                p,a,w,v=ops[i];uid=lib.submit(p,a,w,at,i,v)
                if uid<0:raise ValueError('route, mask or alignment')
                if uid==0:break
                live[uid]=i;i+=1
            self.advance((self.now//self.ck+1)*self.ck)
            for uid in list(live):
                r=self.recv(uid)
                if r:
                    r['poll_ps']=self.now;out[live.pop(uid)]=r
            if self.now>=end:raise TimeoutError(self.name)
        return [out[j] for j in range(len(ops))]
    def single(self,p,off=0,w=False):return self.batch([(p,self.base[p]+off,w,32)])[0]
def topology():
    d=Domain('topology')
    banks=[decode(i<<24) for i in range(1024)]
    assert len({x['bank_uid'] for x in banks})==1024 and Counter(x['die_id'] for x in banks)==dict.fromkeys(range(8),128)
    assert len(cfg['die_types'])==8 and cfg['base_logic_count']==1
    for i in range(1024):
        for off in [0,(1<<24)-32]:
            a=(i<<24)+off;z=decode(a)
            assert (((((z['channel_id']*2+z['pseudo_channel_id'])*2+z['rank_id'])*4+z['bank_group_id'])*4+z['bank_id'])*16384+z['row'])*1024+z['column']*32==a
    errors=[]
    for p,a,w in [(0,d.base[1],0),(1,d.base[2],0),(2,0,0),(1,5,0),(0,2**34,0),(2,d.base[2],1),(0,-32,0)]:
        assert lib.submit(p,a,w,0,0,32)==-1
        errors.append([p,a,w])
    dump('address_checks.json',dict(status='PASS',banks=len(banks),boundary_roundtrips=2048,rejected=errors,aliases=0))
    ref=yaml.safe_load((R/'attacc_bank.yaml').read_text())['MemorySystem']
    yml('hbm3_reference_topology.yaml',dict(source=str(R/'attacc_bank.yaml'),memory=ref,levels=[16,2,2,4,4,16384,32],timing=d.times,transaction_B=32))
    yml('heterogeneous_stack_topology.yaml',cfg)
    yml('unified_backend_config.yaml',dict(topology=cfg,att_link_B_per_pu=H['link'],exp_params=P,timing=d.times,att_ps=M['pu_ps'],exp_ps=PARAM['pu_ps']))
    table('channel_die_mapping.csv',banks)
    table('controller_binding.csv',[dict(slice_id=i,base=i<<28,port=ports[owner(i)],**banks[16*i]) for i in range(64)])
    ids={k:sorted({r[k] for r in banks if r[k]!='N/A'}) for k in ['bank_uid','controller_id','command_bus_id','data_bus_id','tsv_group_id','local_pim_port_id']}
    dump('resource_instance_registry.json',dict(backend='one active HBM3-PIM IDRAM per experiment',resources=ids))
    dump('physical_resource_hierarchy.json',dict(topology=cfg,bank_resources=banks,physical_proof=False))
    groups=[]
    for i in range(3):
        for j in range(i,3):
            for k in ids:
                a,b=[Counter(r[k] for r in banks if r['die_type']==ty[v] and r[k]!='N/A') for v in (i,j)]
                share=[x for x in a.keys()&b.keys() if i!=j or a[x]>1]
                groups.append(dict(left=ty[i],right=ty[j],resource=k,shared_ids=len(share),example=min(share,default='none'),scope='distinct banks, candidate'))
    table('resource_sharing_matrix.csv',groups)
if __name__=='__main__':topology()
