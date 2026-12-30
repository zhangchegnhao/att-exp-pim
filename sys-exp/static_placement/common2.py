import os,json,yaml,csv,hashlib,re,math,itertools
from pathlib import Path
from collections import Counter,defaultdict
s,p,z,u,o,j=[Path(os.environ[x]) for x in ('S','P','Z','U','O','J')]
u=u.resolve()
root=Path.home()/'gpu_hbm_cxl/traces/real/qwen3_30b_a3b'
def read(f):
    f=Path(f)
    return yaml.safe_load(f.read_text()) if f.suffix=='.yaml' else json.loads(f.read_text())
def get(f):return read(o/f)
def save(n,x):
    (o/n).write_text(yaml.safe_dump(x,allow_unicode=True,sort_keys=False) if n.endswith('yaml') else json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def doc(n,t):(o/n).write_text(t.strip()+'\n')
def rows(path):
    with open(path) as f:return list(csv.DictReader(f))
def csvout(n,data):
    with open(o/n,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader()
        for r in data:w.writerow({k:compact(v) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()})
def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def lines(path):
    with open(path) as f:
        for x in f:yield json.loads(x)
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as stream:
        for x in iter(lambda:stream.read(2**20),b''):h.update(x)
    return h.hexdigest()
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def align(n,g):return -(-n//g)*g
page=16384;bank=2**24;stack=2**34;slotsize=2359296
base=read(z/'heterogeneous_hardware_baseline.yaml')
caps=read(z/'die_capacity_model.json')
kinds=['Normal','ATT','EXP']
scenarios=['reference','conservative','optimistic']
model=read('configs/qwen3_30b_a3b.yaml')['model']
template=rows(p/'channel_die_mapping.csv')
def decode(addr):
    if type(addr)!=int or not 0<=addr<6*stack:raise ValueError('BAD_ADDRESS')
    st,x=divmod(addr,stack)
    r=template[x//bank]
    return dict(stack_id=st,die_id=int(r['die_id']),slice_id=x>>28,channel_id=x>>30,pseudo_channel_id=(x>>29)&1,rank_id=x>>28&1,
        bank_group_id=x>>26&3,bank_id=x>>24&3,bank_uid='S'+str(st)+r['bank_uid'][2:],row_id=(x>>10)&16383,column_id=(x>>5)&31,byte_offset=x&31,kind=kinds[['NORMAL_DRAM','ATT_DRAM','EXP_DRAM'].index(r['die_type'])])
def encode(x):
    a=0
    for name,n in zip('stack_id channel_id pseudo_channel_id rank_id bank_group_id bank_id row_id column_id byte_offset'.split(),[6,16,2,2,4,4,16384,32,32]):
        b=int(x[name])
        if not 0<=b<n:raise ValueError(name)
        a=a*n+b
    if int(x['die_id'])!=decode(a)['die_id']:raise ValueError('DIE')
    return a
def validate(a,n,kind,scenario='reference'):
    r=decode(a)
    if a%32 or n<=0 or n%32 or r['kind']!=kind or a%bank+n>caps[scenario][kind]['usable_per_bank_B']:raise ValueError('BOUNDARY')
    return r
registry=[decode(i*bank) for i in range(6144)]
bankids={k:[i for i,r in enumerate(registry) if r['kind']==k] for k in kinds}
slices={k:sorted({i//16 for i in b}) for k,b in bankids.items()}
def tid(l,e,op):return f'model.layers.{l}.mlp.experts.{e}.{op.lower()}_proj.weight'
def route(a,origin,kind,n=32):
    r=validate(a,n,kind)
    if not 0<=origin<6:raise ValueError('ORIGIN')
    local=origin==r['stack_id']
    return dict(controller=f"S{r['stack_id']}.C{r['channel_id']}.CTRL",address_in_stack=a%stack,stack=r['stack_id'],
          requires_fabric=not local,timing='STACK_LOCAL' if local else 'BLOCKED_UNCALIBRATED',latency_ps=None)
def reject(f,*args):
    try:f(*args)
    except (KeyError,ValueError,IndexError):return True
    raise AssertionError(args)

