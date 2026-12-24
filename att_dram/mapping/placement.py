"""Immutable deployment. The page table is the only source of execution addresses."""
from dataclasses import dataclass,asdict,replace
from collections import Counter,defaultdict
from att_dram.microarchitecture.model import ceil
from att_dram.memory.layout import Layout


@dataclass(frozen=True)
class AttentionWorkload:
    hq:int
    hkv:int
    length:int
    dim:int=128
    batch:int=1
    lengths:tuple=()
    arrivals:tuple=()
    layer:int=0
    request:int=0
    step:int=0
    residency:str='prefilled'
    block:int=32
    layout:str='D'
    inputs:str='fp16'
    weight:str='fp16'
    scope:str='layer'

    def __post_init__(self):
        if not 0<self.hkv<=self.hq or self.hq%self.hkv or self.dim not in (64,128,256):
            raise ValueError('shape')
        if self.batch<1 or len(self.sizes)!=self.batch or len(self.times)!=self.batch or min(self.sizes)<1 or min(self.times)<0:
            raise ValueError('requests')
        if self.layout not in ('D','E') or self.block!=32 or self.inputs!=self.weight or self.inputs!='fp16':
            raise ValueError('data format')

    @property
    def g(self):return self.hq//self.hkv
    @property
    def kind(self):return 'MHA' if self.g==1 else 'MQA' if self.hkv==1 else 'GQA'
    @property
    def sizes(self):return self.lengths or (self.length,)*self.batch
    @property
    def times(self):return self.arrivals or (0,)*self.batch
    @property
    def macs(self):return 2*self.hq*self.dim*sum(self.sizes)
    @property
    def logical(self):return 4*self.hkv*self.dim*sum(self.sizes)
    def info(self):
        return dict(**asdict(self),attention=self.kind,G=self.g,useful_macs=self.macs,logical_kv=self.logical)


@dataclass(frozen=True)
class MappingPlan:
    groups:tuple                 # request-major ordered physical bank lists
    mode:int
    shard:str
    design:str
    layout:str
    schedule:str='fifo'
    extents:tuple=()             # request, kv, global block, bank, byte offset
    overhead_ns:int=0

    @property
    def n(self):return max(map(len,self.groups))
    @property
    def bg(self):return max(len({b//4 for b in banks}) for banks in self.groups)
    def info(self):
        return dict(n=self.n,bg=self.bg,mode=self.mode,shard=self.shard,design=self.design,
                    layout=self.layout,schedule=self.schedule)


def capacities(hw):
    return tuple(hw['uneven'] or [hw['capacity']]*hw['banks'])


def validate(w,p,hw):
    if p.design not in ['R0','R3'] or (not hw['dual_reduction'] and p.design!=hw['design']):
        raise ValueError('reduction capability')
    if w.layout!=p.layout or (not hw['dual_layout'] and p.layout!=hw['layout']):
        raise ValueError('layout capability')
    if p.mode not in (1,2,4,8) or p.mode>min(w.g,hw['max_heads']):
        raise ValueError('head capacity')
    if p.schedule not in ['fifo','rr','balanced','interleaved','supply','pressure'] or p.shard not in ['cyclic','contiguous']:
        raise ValueError('policy')
    if min(hw[x] for x in ('slots','remote','fifo','pcontexts','link','control_Bpc'))<1 or w.batch>hw['stream_limit']:
        raise ValueError('buffer budget')
    if hw['gather']<64 or hw['gather']%64 or len(p.groups)!=w.batch*w.hkv:
        raise ValueError('geometry')
    if not 0<hw['banks']<=16 or len(capacities(hw))!=hw['banks'] or max(capacities(hw))>16777216:
        raise ValueError('physical rank')
    for banks in p.groups:
        if len(set(banks))!=len(banks) or not banks or min(banks)<0 or max(banks)>=hw['banks']:
            raise ValueError('bank list')


def block_owner(order,k,count,shard):
    return order[k%len(order) if shard=='cyclic' else k*len(order)//count]


def deploy(w,p,hw,old=None,adjust=False):
    """Pin all old pages. A partial block never changes owner on append."""
    validate(w,p,hw)
    if old and (old.layout!=p.layout or (old.groups!=p.groups and not adjust)):
        raise ValueError('explicit migration required')
    slots=Counter()
    cap=capacities(hw)
    page=w.block*w.dim*4
    table={}
    used=set()
    for r,j,k,b,addr in (old.extents if old else p.extents):
        if not (0<=r<w.batch and 0<=j<w.hkv and 0<=k<ceil(w.sizes[r],w.block) and 0<=b<hw['banks']):
            raise ValueError('address identity')
        if (r,j,k) in table or (b,addr) in used or addr%page or addr<0 or addr+page>cap[b]:
            raise ValueError('alias, padding or capacity')
        table[r,j,k]=(b,addr)
        used.add((b,addr))
        slots[b]=max(slots[b],addr+page)
    for r,L in enumerate(w.sizes):
        count=ceil(L,w.block)
        for j in range(w.hkv):
            order=p.groups[r*w.hkv+j]
            for k in range(count):
                if (r,j,k) in table:continue
                if p.shard=='contiguous' and old and not adjust:
                    last=table[r,j,k-1][0]
                    start=order.index(last)
                    order2=order[start:]+order[:start]
                    b=next((b for b in order2 if slots[b]+page<=cap[b]),None)
                else:
                    b=block_owner(order,k,count,p.shard)
                if b is None or slots[b]+page>cap[b]:
                    raise ValueError('insufficient KV capacity')
                table[r,j,k]=(b,slots[b])
                slots[b]+=page
    ext=tuple((*key,*table[key]) for key in sorted(table))
    if (len(ext)*hw['extent_B']+len(p.groups)*hw['group_B']+sum(map(len,p.groups))+
        hw['schedule_B']*w.batch+16*hw['bank_B']>hw['controller_budget_B']):
        raise ValueError('descriptor budget')
    return replace(p,extents=ext)


class Page:
    """One aligned K page and one aligned V page. No inter-bank address alias."""
    segment=Layout.segment

    def __init__(self,w,r,j,k,b,base):
        self.stream=r*w.hkv+j
        self.kv=j
        self.global_block=k
        self.bank=b
        self.base=base
        self.dim=w.dim
        self.T=16
        self.token=w.layout=='E'
        self.burst=32

    def shard(self,t):
        return self.bank,self.global_block*32+t%32

    def offset(self,v,t,f):
        i=t%32
        linear=i*self.dim+f if not v or self.token else (i//16*self.dim+f)*16+i%16
        return self.base+2*(int(v)*32*self.dim+linear)

    def address(self,v,t,f):
        return self.bank*16777216+self.offset(v,t,f)


def index(w,p):
    pages=defaultdict(list)
    for r,j,k,b,addr in p.extents:
        pages[r,j,b].append(Page(w,r,j,k,b,addr))
    return pages
