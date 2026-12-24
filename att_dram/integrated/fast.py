"""Compiled S0 windows with a lossless handoff to Python for partial pages and append."""
from ctypes import c_int64,CDLL
from functools import lru_cache
from pathlib import Path
from collections import Counter,deque
import subprocess,tempfile
from att_dram.mapping.supply import Supply
from att_dram.pipeline.memory import Engine

@lru_cache(None)
def load():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'kernel.so'
        subprocess.run(['g++','-std=c++17','-fPIC','-shared','-O3',str(Path(__file__).with_name('window.cpp')),'-o',str(path)],check=True)
        so=CDLL(str(path))
    so.quantum.restype=None
    so.quantum.argtypes=[__import__('ctypes').POINTER(c_int64)]*2+[c_int64]
    assert so.sizes()==121,so.sizes()
    return so.quantum


class Memory(Supply):
    scalar='cmd nextact read write link lastact ref barrier service'.split()
    stat='ACT PRE RD REFab hit miss conflict timing_ticks link_ticks'.split()
    def pack(self):
        if getattr(self,'native',None) is not None:return self.native
        a=self.native=(c_int64*121)()
        for k,name in enumerate(['open','act','pre','cas']):a[k*16:k*16+16]=getattr(self,name)
        a[80:89]=[getattr(self,k) for k in self.scalar]
        a[89:89+len(self.window)]=list(self.window)
        a[93:93+len(self.inflight)]=list(self.inflight)
        a[109:112]=[len(self.window),len(self.inflight),self.peak]
        return a

    def sync(self):
        a=getattr(self,'native',None)
        if a is None:return
        for k,name in enumerate(['open','act','pre','cas']):setattr(self,name,a[k*16:k*16+16])
        for b in range(16):self.loads[b]+=a[64+b]
        for k,v in zip(self.scalar,a[80:89]):setattr(self,k,v)
        self.paths[0]=self.link
        self.window=deque(a[89:89+a[109]],maxlen=4)
        self.inflight=deque(a[93:93+a[110]])
        self.peak=a[111]
        for k,v in zip(self.stat,a[112:121]):self.stats[k]+=v
        self.stats['link_ps']+=a[114]*self.service
        self.stats['read_bytes']+=a[114]*32
        self.request+=a[114]
        self.native=None

    def submit(self,*args,**kwargs):
        self.sync()
        return super().submit(*args,**kwargs)


class Window:
    def __init__(self,j,kind,t):
        self.j,self.b,self.s,self.kind=j,j.bank,j.bank.sim,kind
        self.origin=t
        self.kernel=load()
        self.a=a=(c_int64*1500)()
        self.gather=kind=='pv' and j.layout.token
        a[16:20]=[self.b.gw,self.b.gr,*self.b.pages]
        a[20:26]=[t,self.b.id,j.layout.base,j.r,int(kind=='pv'),int(self.gather)]
        self.d=self.s.d
        self.s.at(t,self.step)

    def enqueue(self,t):
        self.s.at(t,self.step)

    def step(self,t):
        a=self.a
        self.kernel(a,self.d.pack(),t)
        if not a[1]:
            self.s.at(a[0],self.step if self.gather and a[26]%64 else self.enqueue)
            return
        j,b,s=self.j,self.b,self.s
        if self.gather:
            b.gw,b.gr=a[16:18]
            b.pages[:]=a[18:20]
            s.stats['gather_wr']+=8192
            s.stats['gather_rd']+=8192
        for h in range(j.r):
            if self.kind=='pv':s.at(a[2+h],b.output,j,h)
            else:s.at(a[2+h],s.bg.arrive,j,h,32)
        stat=Counter(dict(zip('memory operand raw fill drain context'.split(),a[10:16])))
        stat.update(issues=256*j.r,macs=4096*j.r)
        if self.kind=='pv':stat.update(partial_read_bytes=j.r*512,partial_write_bytes=j.r*512)
        s.at(a[1],b.finish,j,self.kind,stat)
