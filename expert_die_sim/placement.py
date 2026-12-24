"""Static residency in Ch0/pCh0/Ra0. A slot spans the same rows on each member."""
from collections import Counter
import numpy as np
from expert_sim.computing_group import Placement, capacity, shape


def topology(banks, width, stripe=False):
    if banks not in (8,16) or width not in (1,2,4,8):
        raise ValueError('unsupported topology')
    ids = sorted(range(banks), key=lambda x:x%4) if stripe else list(range(banks))
    return [ids[i:i+width] for i in range(0,banks,width)]


class Residency:
    def __init__(self, p, groups, assignments):
        ids = sum(groups, [])
        n = len(groups[0])
        if len(set(ids))!=len(ids) or any(len(g)!=n for g in groups):
            raise ValueError('invalid ECG partition')
        self.rows = {}
        self.used = dict.fromkeys(ids,0)
        self.groups = groups
        cap = capacity(p,n)
        gu, down = shape(p,n)
        slots = Counter()
        for key,j in assignments:
            if key in self.rows or not 0<=j<len(groups):
                raise ValueError('duplicate residency or invalid ECG')
            layer,e = key
            members = groups[j]
            loc = Placement(p,members,slots[j])
            for b,a in zip(members,loc.bases):
                assert a==(b<<24)+self.used[b] and a%1024==0
                self.used[b]+=2*gu+down
                if self.used[b]>cap['available_per_bank']:
                    raise ValueError('CAPACITY_INFEASIBLE')
            self.rows[key]=dict(layer_id=layer,expert_id=e,ecg_id=j,slot=slots[j],
                physical_bank_ids=members,physical_bg_ids=[b//4 for b in members],
                gate_weight_addresses=loc.bases,up_weight_addresses=[a+gu for a in loc.bases],
                down_weight_addresses=[a+2*gu for a in loc.bases],
                useful_weight_bytes=6*p['hidden']*p['intermediate'],
                allocated_weight_bytes=n*cap['shard_bytes'],padding_bytes=n*cap['padding'])
            slots[j]+=1


def objective(mapping,f,c,groups):
    load=np.bincount(mapping, weights=f, minlength=groups)
    pairs=np.triu(c,1)
    same=np.equal.outer(mapping,mapping)
    return (float(load.max()/load.mean()) if load.sum() else 0.,
            float(pairs[same].sum()/pairs.sum()) if pairs.sum() else 0.)


def assign(strategy,groups,limit,f,c,beta=0.,seed=101):
    """E3/E5 target homogeneous service, E4 sees pair counts only."""
    n=len(f)
    if n>groups*limit:
        raise ValueError('CAPACITY_INFEASIBLE')
    base=np.arange(n)*groups//n
    if strategy=='E0': return base.tolist()
    if strategy=='E1': return (np.arange(n)%groups).tolist()
    if strategy=='E2': return np.random.default_rng(seed).permutation(base).tolist()
    if strategy not in ('E3','E4','E5'): raise ValueError(strategy)
    alpha = int(strategy!='E4')
    beta = {'E3':0,'E4':1,'E5':beta}[strategy]
    weight=f*groups/max(1,f.sum())*alpha
    pair=c*beta/max(1,np.triu(c,1).sum())
    order=sorted(range(n),key=lambda i:(-weight[i],-pair[i].sum(),i))
    bins=[[] for _ in range(groups)]
    load=np.zeros(groups)
    m=[-1]*n
    for i in order:
        def score(g):
            return (load[g]+pair[i,bins[g]].sum(),len(bins[g]),g)
        g=min((g for g in range(groups) if len(bins[g])<limit),key=score)
        bins[g].append(i)
        m[i]=g
        load[g]+=weight[i]
    def cost(v):
        a,b=objective(v,f,c,groups)
        return alpha*a+beta*b
    for _ in range(12):
        best=cost(m)
        result=m
        for i in range(n):
            for j in range(i):
                if m[i]==m[j]: continue
                v=m.copy()
                v[i],v[j]=v[j],v[i]
                score_v=cost(v)
                if score_v<best-1e-12:
                    best,result=score_v,v
        if result is m:break
        m=result
    return m
