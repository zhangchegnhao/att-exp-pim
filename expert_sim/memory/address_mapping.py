"""Single expert. Each dot starts on a transaction (W2: row) boundary."""
from bisect import bisect_right
from typing import NamedTuple

class Physical(NamedTuple):
    channel:int
    pseudo_channel:int
    rank:int
    bank_group:int
    bank:int
    row:int
    column:int
    transaction_offset:int

class Logical(NamedTuple):
    expert_id:int
    matrix_type:str
    global_row:int
    global_column:int
    local_bank_id:int

def decode(a):
    if not 0<=a<2**34: raise ValueError(a)
    return Physical(*(a>>s & mask for s,mask in zip((30,29,28,26,24,10,5,0),(15,1,1,3,3,16383,31,31))))

def scope(op,p):
    if op not in ('PB','SB','AB','RD'): raise ValueError(op)
    return [(p.channel,u,r,g,b) for u in range(2) for r in range(2) for g in range(4) for b in range(4)
            if op=='AB' or b==p.bank and (op=='SB' or (r,g)==(p.rank,p.bank_group) and (op=='PB' or u==p.pseudo_channel))]

class Mapping:
    def __init__(self,layout='B',order=0,h=2048,i=768,tile=8):
        if h%4 or i%4 or order not in (0,1,2) or layout not in ('A','B'): raise ValueError()
        self.layout=layout
        self.dots={}
        self.spans=[[] for _ in range(4)]
        self.starts=[[] for _ in range(4)]
        self.useful=0
        self.allocated=0
        for b in range(4):
            base=b<<24
            def emit(op,row,col,n):
                nonlocal base
                self.dots[op,row,b]=(base,col,n)
                self.spans[b].append((op,row,col,n))
                self.starts[b].append(base)
                unit=1024 if order==2 else 32
                size=((2*n+unit-1)//unit)*unit
                self.useful+=2*n
                self.allocated+=size
                base+=size
            m=i//4
            step=tile if order else m
            for lo in range(0,m,step):
                for op in ['Gate','Up']:
                    for j in range(lo,min(lo+step,m)):
                        emit(op,b*m+j,0,h)
            for j in range(h if layout=='A' else h//4):
                emit('Down',j if layout=='A' else b*h//4+j,b*m if layout=='A' else 0,m if layout=='A' else i)
            if base>(b+1)<<24: raise OverflowError()
    def address(self,logical):
        expert,op,row,col,b=logical
        a,c,n=self.dots[op,row,b]
        if expert or not c<=col<c+n: raise ValueError(logical)
        return a+2*(col-c)
    def inverse(self,a):
        p=decode(a)
        if any(p[:4]) or a%2: raise ValueError(a)
        b=p.bank
        j=bisect_right(self.starts[b],a)-1
        op,r,c,n=self.spans[b][j]
        offset=(a-self.starts[b][j])//2
        return Logical(0,op,r,c+offset,b) if offset<n else None
