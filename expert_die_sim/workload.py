"""Route before deployment. All times are integer PU cycles."""
import numpy as np

def routes(w,n,k,seed,experts=16,shift='stable'):
    if not 0<=k<=experts: raise ValueError('K')
    rng=np.random.default_rng(seed)
    ids=np.arange(experts)
    if w in ('W0','W1','W2'):
        weights=(ids+1.)**(-{'W0':0,'W1':.6,'W2':1.2}[w])
        if shift=='frequency': weights=weights[::-1]
        return [rng.choice(ids,k,replace=False,p=weights/weights.sum()).tolist() for _ in range(n)]
    if not k:return [[] for _ in range(n)]
    if experts%k: raise ValueError('matched blocks need K dividing resident count')
    # Matched marginals per complete block. Random cluster order, no repeated ID.
    out=[]
    while len(out)<n:
        if rng.random()<{'C0':0,'C1':.375,'C2':.875}[w]:
            base=ids if shift!='coactivation' else ids.reshape(k,-1).T.flatten()
            block=rng.permutation(base.reshape(-1,k))
        else:
            block=rng.permutation(ids).reshape(-1,k)
        out.extend(block.tolist())
    return out[:n]

def statistics(seq,experts=16):
    x=np.zeros((len(seq),experts),dtype=np.int64)
    for i,row in enumerate(seq):
        assert len(row)==len(set(row)) and all(0<=e<experts for e in row)
        x[i,row]=1
    c=x.T@x
    np.fill_diagonal(c,0)
    return x.sum(0),c

def arrivals(mode,n,period,seed):
    # Return n arrivals and the next arrival boundary for a half-open observation.
    if mode=='A0': t=np.zeros(n+1)
    elif mode=='A1': t=np.arange(n+1)*period
    elif mode=='A2': t=np.r_[0,np.cumsum(np.random.default_rng(seed+300000).exponential(period,n))]
    elif mode=='A3':
        j=np.arange(n+1)
        t=(j//4*4+j%4/4)*period
    else: raise ValueError(mode)
    return np.rint(t).astype(int).tolist()

def tasks(seq,times,layer=0):
    out=[]
    for token,row in enumerate(seq):
        if len(row)!=len(set(row)):raise ValueError('duplicate within token')
        for e in row:
            out.append(dict(task_id=len(out),token_id=token,layer_id=layer,expert_id=e,
                token_arrival_time=times[token],task_arrival_time=times[token],input_id=f'{layer}/{token}'))
    return out
