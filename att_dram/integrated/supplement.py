"""Matched active-Bank layer, W1 fixed waves and long local-unit probes."""
from .campaign import Campaign,config,hardware,W,write_csv,write_json,ProcessPoolExecutor,product

def measure(d):
    root=d/'supplement'
    for name in ['workloads','raw']:(root/name).mkdir(parents=True,exist_ok=True)
    c=Campaign(root)
    for top,bw,n in product(['S0','S1','S2'],[4,8,16,32],[1,2,4,8,16]):
        c.add('matched',W(8,2,512),h=hardware(supply=top,link=bw),n=n,hot=True,tag='matched')
    for b in [1,2,4,8,16,32]:
        c.add('w1_fixed',W(32,4,128,batch=b),tag='fixed_uniform')
    for L in [1024,4096]:
        for field,values in [('fma',[1,2,4]),('gamma',['early','late']),('exp',[1,2,4]),
            ('norm',['fma','multiply']),('pcontexts',[2,4,8]),('srnu',[2,4,8])]:
            for val in values:
                c.add('long_units',W(32,4,L),h=hardware(**{field:val}),tag=f'{field}={val}')
    assert not c.reject
    write_json(root/'workloads/inputs.json',c.ids)
    write_csv(root/'raw/index.csv',c.cases)
    with ProcessPoolExecutor(config()['study']['workers']) as pool:c.drain(pool)
    assert all(c.results[row['timing']]['metrics']['active_banks']==len(c.ids[row['id']]['p']['groups'][0])
               for row in c.cases if row['axis']=='matched')
