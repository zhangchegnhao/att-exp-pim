"""Bank-local allocation and reversible byte addresses for FP16 key/value stores."""
from dataclasses import dataclass
from att_dram.microarchitecture.model import ceil


def up(x, a):
    return ceil(x,a)*a


@dataclass
class Layout:
    name: str
    dim: int
    block: int
    tile: int
    length: int
    word: int
    mem: dict
    kv: int = 0
    domain: int = 0     # optional fixed partition count for colocated streams
    stream: int = 0

    def __post_init__(self):
        m = self.mem
        self.row = m['row']
        self.burst = m['burst']
        self.banks = m['banks']
        self.bank_size = m['org'][5]*m['org'][6]*m['org'][7]*m['org'][8]//8
        if self.row%self.burst or self.name not in 'ABCDE' or self.banks>m['org'][4]:
            raise ValueError('geometry')
        self.region = self.bank_size//max(1,self.domain)//2
        if self.stream >= max(1,self.domain):
            raise ValueError('stream namespace')
        self.kbase = self.region*2*self.stream
        self.vbase = self.kbase+self.region
        self.token = self.name in ('A','E')
        local = ceil(self.length,self.block*self.banks)*self.block
        self.T = (1 if self.token else max(m['reserve'],up(local,m['reserve'])) if self.name=='B'
                  else self.block if self.name=='C' else self.tile)
        self.step = min(self.block,self.tile) if self.name in 'ADE' else self.block
        if self.block % self.step or (not self.token and self.T%self.step):
            raise ValueError('unsupported block/tile split')
        align = m['alignment']
        self.pitch = up(2*self.T,self.word) if align=='word' else 2*self.T
        if align=='row':
            self.pitch = 1 << (2*self.T-1).bit_length() if 2*self.T<=self.row else up(2*self.T,self.row)
        self.stride = 2*self.dim if self.token else self.dim*self.pitch
        self.lead = self.burst if align=='cross' else 0
        if align=='row' and not self.token:
            self.stride = up(self.stride,self.row)
        self.vbase += self.lead
        self.org = m['org']
        self.group = self.kv % self.org[3]
        self.rank = self.kv // self.org[3] % self.org[2]
        self.pch = self.kv // (self.org[3]*self.org[2]) % self.org[1]
        self.channel = self.kv // (self.org[3]*self.org[2]*self.org[1])
        if self.channel>=self.org[0]:
            raise OverflowError('out of channels')
        self.base = (((self.channel*self.org[1]+self.pch)*self.org[2]+self.rank)*self.org[3]+self.group)*self.org[4]*self.bank_size
        self.capacity(self.length)

    def shard(self,t):
        b,i = divmod(t,self.block)
        return b%self.banks, b//self.banks*self.block+i

    def offset(self,v,t,f):
        if not v:
            return self.kbase+2*(t*self.dim+f)
        if self.token:
            return self.vbase+2*(t*self.dim+f)
        return self.vbase+t//self.T*self.stride+f*self.pitch+t%self.T*2

    def address(self,v,t,f):
        if not (0<=t<self.length and 0<=f<self.dim):
            raise IndexError((t,f))
        bank,local = self.shard(t)
        return self.base+bank*self.bank_size+self.offset(v,local,f)

    def decode(self,addr):
        idx,b = divmod(addr,self.bank_size)
        idx,bank = divmod(idx,self.org[4])
        idx,bg = divmod(idx,self.org[3])
        idx,rank = divmod(idx,self.org[2])
        channel,pch = divmod(idx,self.org[1])
        row,within = divmod(b,self.row)
        column,byte = divmod(within,self.burst)
        # Synthetic die label only. IDRAM has ranks, no die field.
        return dict(stack=0,die_proxy=rank*4+channel%4,channel=channel,pch=pch,rank=rank,
                    bg=bg,bank=bank,row=row,column=column,byte=byte)

    def inverse(self,addr):
        bank,b = divmod(addr-self.base,self.bank_size)
        if bank<0 or bank>=self.banks or b%2:
            return None
        v = int(b>=self.vbase)
        off = b-(self.vbase if v else self.kbase)
        if v and not self.token:
            tile,inner = divmod(off,self.stride)
            f,x = divmod(inner,self.pitch)
            if x>=2*self.T or f>=self.dim:
                return None
            j = tile*self.T+x//2
        else:
            j,f = divmod(off//2,self.dim)
        t = (j//self.block*self.banks+bank)*self.block+j%self.block
        return (v,t,f) if 0<=t<self.length else None

    def capacity(self,n):
        if n>self.length:
            raise OverflowError('grow via a new reservation')
        allocated = padded = pages = entries = 0
        for bank in range(self.banks):
            j = n//(self.block*self.banks)*self.block+min(self.block,max(0,n%(self.block*self.banks)-bank*self.block))
            if not j:
                continue
            chunks = ceil(j,self.T)
            a,b = j*self.dim*2, chunks*self.stride+self.lead
            x,y = up(a,self.mem['allocation']),up(b,self.mem['allocation'])
            if max(x,y)>self.region:
                raise OverflowError('bank region full')
            allocated += x+y
            padded += b-a
            pages += x+y-a-b
            entries += ceil(j,self.block)+(ceil(j,self.block) if self.token else chunks)
        logical = n*self.dim*4
        return dict(logical_bytes=logical,allocated_bytes=allocated,overhead=allocated-logical,
                    tile_or_reserve_padding=padded,page_waste=pages,
                    storage_efficiency=logical/allocated if allocated else 1,
                    mapping_bytes=entries*self.mem['table_entry'],valid_bytes=ceil(n,8))

    def segment(self,v,t,f,count):
        """Contiguous vector range, in bank-local byte space."""
        start = self.offset(v,t,f)
        return range(start//self.burst*self.burst,start+count*2,self.burst)
