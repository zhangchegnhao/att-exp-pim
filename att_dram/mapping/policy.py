"""Finite deployment search, shared by heuristic policies and bounded oracle."""
from collections import Counter,defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import product
from time import perf_counter_ns
from att_dram.microarchitecture.model import ceil,HW,Mode
from att_dram.microarchitecture.simulator import measure
from att_dram.reduction import Reduction_Cost
from att_dram.reduction.cost import configuration
from .placement import MappingPlan,deploy,capacities,block_owner


@lru_cache(None)
def Sharing_Cost(G,R,d,valid_tokens,MAC_lanes,context_budget):
    if R>min(G,context_budget) or MAC_lanes!=16:
        raise ValueError('reuse or lane budget')
    h=HW(**dict(base_pu(),dim=d,bw=32))
    z=measure(h,Mode('temporal',R),G,valid_tokens)
    return dict(compute=z['total_cycles'],reads=z['transferred_kv_bytes'],raw=z['raw'],
                scans=ceil(G,R),batch_eff=G/(R*ceil(G,R)),macs=z['macs'])


@lru_cache(None)
def phase4():
    return configuration()


def base_pu():
    return phase4()["pu"]


def geometry(n,g,limit):
    """Unique rotations within and across BGs, including a partial first BG."""
    if not 1<=g<=min(n,4,ceil(limit,4)) or n>4*g or n>limit:return ()
    variants={}
    for turn,shift in product(range(ceil(limit,4)),range(min(4,limit))):
        order=tuple(4*((turn+i%g)%ceil(limit,4))+(shift+i//g)%min(4,limit) for i in range(n))
        if max(order)<limit and len(set(order))==n:
            variants.setdefault(order,None)
    return tuple(variants)


def allocation(w,hw,n,g,shard,width=1,hot=False):
    """Incremental beam tracks simultaneous loads of all assigned KV groups."""
    sets=geometry(n,g,hw['banks'])
    if not sets:return
    cap=capacities(hw)
    pages=tuple(c//(w.dim*128) for c in cap)
    beam=[((),(0,)*len(cap))]
    for r,L in enumerate(w.sizes):
        count=ceil(L,32)
        load=Counter(block_owner(range(n),k,count,shard) for k in range(count))
        for j in range(w.hkv):
            ranked=[]
            for groups,old in beam:
                for order in sets[:1] if hot else sets:
                    use=list(old)
                    for slot,a in load.items():use[order[slot]]+=a
                    if any(x>c for x,c in zip(use,pages)):continue
                    bg=[sum(use[k:k+4]) for k in range(0,len(use),4)]
                    # Equal-load alternatives account for remaining unequal capacity.
                    rank=(max(use),sum(x*x for x in use),max(bg),sum(x*x for x in bg),
                          sum(x/max(y,1) for x,y in zip(use,pages)))
                    ranked.append((rank,groups+(order,),tuple(use)))
            ranked.sort(key=lambda q:q[0])
            beam=[]
            seen=set()
            for _,path,loadvec in ranked:
                if loadvec in seen:continue
                beam.append((path,loadvec))
                seen.add(loadvec)
                if len(beam)>=width:break
            if not beam:return
    for path,_ in beam: yield path


def runtime(w,p,hw):
    """Only admitted requests can affect one another. Physical pages stay pinned."""
    if w.batch==1:return 'fifo'
    if len(set(w.times))>1:return 'rr'
    if w.batch>hw['pcontexts']:return 'pressure'
    if len(set(w.sizes))>1:return 'balanced'
    return 'interleaved'


def candidates(s,w,hw,width=None,oracle=False,resident=None):
    v=s['matrix']
    width=width or v['beam']
    choices=[]
    attempts=0
    if resident:
        if not resident.extents:raise ValueError('resident pages missing')
        for t in v['modes']:
            attempts+=1
            if t<=min(hw['max_heads'],w.g):
                for sched in (v['schedules'] if w.batch>1 else ['fifo']):
                    choices.append(deploy(w,replace(resident,mode=t,schedule=sched),hw))
        return choices,max(attempts,len(choices))
    for n,g,sh in product(v['banks'],v['bgs'],v['plans']):
        attempts+=width*len(v['modes'])
        if not oracle and n>ceil(max(w.sizes),32):continue
        for groups in allocation(w,hw,n,g,sh,width):
            for t in v['modes']:
                if t>min(w.g,hw['max_heads']):continue
                p=MappingPlan(groups,t,sh,hw['design'],w.layout)
                try:
                    p=deploy(w,replace(p,schedule=runtime(w,p,hw)),hw)
                except ValueError:continue
                choices.append(p)
    if not choices:raise ValueError('no feasible mapping')
    return choices,attempts


def fixed(w,hw,n,t=None,g=None,shard='cyclic',hot=False,schedule='fifo'):
    n=min(n,hw['banks'])
    g=g or ceil(n,4)
    t=t or max(x for x in (1,2,4,8) if x<=min(hw['max_heads'],w.g))
    groups=next(allocation(w,hw,n,g,shard,hot=hot),None)
    if not groups:raise ValueError('allocation failed')
    return deploy(w,MappingPlan(groups,t,shard,hw['design'],w.layout,schedule),hw)


def baseline(s,w,hw,name):
    limit=hw['banks']
    if name=='M0':
        t=max(x for x in (1,2,4) if x<=min(hw['max_heads'],w.g))
        n=min(s['matrix']['static_bank'],limit)
        return fixed(w,hw,n,t,hot=True)
    if name=='M1':
        for n in s['matrix']['banks']:
            try:return fixed(w,hw,n)
            except ValueError:pass
        raise ValueError('head placement infeasible')
    if name=='M2':return fixed(w,hw,limit)
    if name=='M3':return fixed(w,hw,1 if w.g==1 else limit if w.hkv==1 else min(4,limit))
    if name=='HT':return fixed(w,hw,max(1,limit//w.hkv))
    if name=='G':return fixed(w,hw,min(limit,4))
    raise KeyError(name)


class Costs:
    def __init__(self,s,supply,offline=True):
        self.s=s
        self.v=v=s['matrix']
        self.bw={(r['supply'],int(r['link']),int(r['banks']),int(r['bgs'])):float(r['aggregate']) for r in supply}
        self.red={}
        self.offline=offline
        self.coef=v['search_coefficients']
        self.static={}
        self.margin=v['confidence']

    def reduction(self,w,hw,n,g,t,skew):
        key=(n,g,t,w.dim,skew,hw['design'],hw['pch'],hw['pcontexts'],hw['fifo'],hw['remote'])
        if key not in self.red:
            if not self.offline:raise KeyError('offline reduction table missing '+str(key))
            spec=dict(phase4(),pu=dict(self.s['pu'],dim=w.dim))
            a=[i*skew for i in range(n)]
            z=Reduction_Cost(n,g,t,a,dict(pch=hw['pch']),
                {k:hw[k] for k in ('pcontexts','remote','fifo')},
                dict(length=n*32,design=hw['design'],active=t),spec=spec)['metrics']
            self.red[key]=(z['tail'],z['state_physical'],z['pch_state_beats'],z['bg_state_beats'],z['pch_ops'],z['norm_service'])
        return self.red[key]

    def features(self,w,p,hw):
        cpu,traffic,mac,counts=Counter(),Counter(),Counter(),Counter()
        groups=defaultdict(Counter)
        raw=0
        r=p.mode
        for req,j,k,b,_ in p.extents:
            n=min(w.sizes[req]-k*32,32)
            f=Sharing_Cost(w.g,r,w.dim,n,16,hw['max_heads'])
            traffic[b]+=f['reads']
            cpu[b]+=f['compute']
            raw+=f['raw']
            counts[b]+=1
            mac[b]+=f['macs']
            groups[req,j][b]+=f['compute']
        def buckets(q):
            z=Counter()
            for b,v in q.items():z[b//4]+=v
            return z
        bg=buckets(traffic)
        b=max(traffic.values())
        total=sum(traffic.values())
        width=hw['link']
        scope=hw['supply']
        # Closest measured traffic class, never infer linear scaling from port count.
        def match(x):
            return 10*abs(x[2]-len(cpu))+abs(x[3]-len(bg))
        near=min((x for x in self.bw if x[:2]==(scope,width)),key=match)
        sustainable=self.bw[near]
        bank_link=b/width
        bg_link=max(bg.values())/width if scope=='S1' else 0
        pch_link=total/width if scope=='S0' else 0
        cmd=total/32*self.s['memory']['tCK_ps']/self.s['memory']['pu_ps']*(4 if scope=='S0' else 2)
        gather=b/self.s['memory']['local_width'] if p.layout=='E' else 0
        memory=max(bank_link,bg_link,pch_link,cmd,total/sustainable,gather)
        comp=max(cpu.values())
        soft=max(buckets(mac).values())/(4*w.dim)
        tail=wire=pch=bgbeats=ops=norm=0
        for load in groups.values():
            n,g=len(load),len({x//4 for x in load})
            skew=min(self.v['arrival_skews'],key=lambda x:abs(x-(max(load.values())-min(load.values()))/max(1,n-1)))
            for left in range(w.g,0,-r):
                t=min(r,left)
                # Odd tail batches are composed from power-of-two table entries.
                while t:
                    a=1<<(t.bit_length()-1)
                    q=self.reduction(w,hw,n,g,a,skew)
                    tail=max(tail,q[0])
                    wire+=q[1]
                    pch+=q[2]
                    bgbeats+=q[3]
                    ops+=q[4]
                    norm+=q[5]
                    t-=a
        service=max(pch,bgbeats/max(1,len(bg)),ops/4,norm/hw['pcontexts'])
        return dict(compute=comp,bank_supply=bank_link,bg_supply=bg_link,pch_supply=pch_link,command=cmd,
            gather=gather,sustainable=sustainable,supply=memory,softmax=soft,raw=raw,
            predicted_bytes=total,state_est=wire,tail_est=tail,service=service,
            peak_macs=max(mac.values()),mean_macs=w.macs/len(cpu),bg_peak=max(bg.values()),
            lower_bound=max(comp,bank_link,bg_link,pch_link,cmd),scans=ceil(w.g,r))

    def vector(self,f,flags=(1,1,1)):
        share,supply,reduce=flags
        a=f['compute'] if share else f['peak_macs']/16
        b=f['supply']*(1 if share else 1/f['scans']) if supply else 0
        soft=f['softmax'] if supply else 0
        red=f['tail_est'] if reduce else 0
        service=f['service'] if reduce else 0
        return [max(a,b,soft,service),min(a,b),soft,service,max(0,a-b),red]

    def score(self,f,flags=(1,1,1)):
        return sum(x*y for x,y in zip(self.coef,self.vector(f,flags)))

    def fit(self,features,times):
        import numpy as np
        x=np.array([self.vector(f) for f in features])/np.asarray(times)[:,None]
        prior=np.asarray(self.coef)
        # Positive ridge, relative residuals, shrunk towards the resource model.
        a=prior.copy()
        for _ in range(80):
            for i,col in enumerate(x.T):
                a[i]=max(.01,(col@(1-x@a+col*a[i])+.1*prior[i])/(col@col+.1))
        self.coef=a.tolist()

    def choose(self,w,hw,pool,features,flags=(1,1,1)):
        rank=sorted(range(len(pool)),key=lambda i:(self.score(features[i],flags),i))
        best=rank[0]
        # Guard against noisy near-ties. Never look up test measurements.
        if flags==(1,1,1):
            top=rank[:self.v['topk']]
            near=[i for i in top if self.score(features[i])<=self.score(features[best])*(1+self.margin)]
            best=min(near,key=lambda i:(features[i]['state_est'],features[i]['predicted_bytes'],self.score(features[i])))
        return best,rank
