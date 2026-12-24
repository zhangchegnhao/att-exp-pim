import numpy as np
from .workload import statistics
from .placement import objective

def group_metrics(rows,seq,at):
    by_id=[[] for _ in seq]
    for r in rows:by_id[r['token_id']].append(r)
    out=[]
    for i,rs in enumerate(by_id):
        assert sorted(r['expert_id'] for r in rs)==sorted(seq[i])
        if not rs:continue
        end=max(x['end'] for x in rs)
        out.append(dict(token_id=i,arrival=at[i],end=end,token_group_latency=end-at[i],
                        experts=seq[i],distinct_ecgs=len({x['ecg_id'] for x in rs})))
    return out

def throughput(rows,a,b):
    return sum(a<=r['end']<b for r in rows)*1e9/(b-a)

def depth(rows,t):
    return sum(r['task_arrival_time']<t<=r['start'] for r in rows)

def summarize(world,stats,d,at,seq,m,f):
    rows=world.records
    tokens=group_metrics(rows,seq,at)
    warm=d['warm']
    a,b=at[warm],at[-1]
    end=world.q.now
    if d['mode']=='A0':b=end+1
    size=len(rows)
    g=d['g']
    nr=16//g
    r=dict(begin=a,arrival_stop=at[-1],measurement_end=b,makespan=end,drain=max(0,end-at[-1]),
           tasks=size,groups=len(tokens),finite_rate=size*1e9/end,finite_group_rate=len(tokens)*1e9/end,
           expert_throughput=throughput(rows,a,b),group_throughput=throughput(tokens,a,b),
           injection=d['n']*d['k']*1e9/(b-a) if d['mode']!='A0' else None,
           unfinished=sum(x['end']>=at[-1] for x in rows),queued_stop=depth(rows,at[-1]),
           queue_trend=[depth(rows,a+(b-a)*j//4) for j in range(5)],
           mac_busy=stats['mac_busy_cycles']/(end*16),mac_util=stats['macs']/(end*512),
           weight_wait=stats['weight_supply_stall_cycles'],arbitration=stats['arbitration_wait'],
           command_busy=int(world.channel.windows[:,:,7].sum())/((end-1)*1000//769),
           supply_bytes=stats['physical_weight_payload_bytes'],status='PASS')
    assert stats['macs']==size*4718592 and r['supply_bytes']==size*9437184
    for arr,key,label in [(rows,'response','expert_latency'),(rows,'service','service'),
                          (rows,'queue_wait','queue_wait'),(tokens,'token_group_latency','token_group_latency')]:
        v=[x[key] for x in arr if x['token_id']>=warm]
        for name,val in zip(['mean','p50','p95','max'],[np.mean(v),np.median(v),np.percentile(v,95),max(v)]):
            r[name+'_'+label]=float(val)
        r['p99_'+label]=None
    queues=[]
    for j in range(nr):
        rs=[x for x in rows if x['ecg_id']==j]
        load=sum(x['service'] for x in rs)
        queues.append(dict(ecg_id=j,expert_count=m.count(j),tasks=len(rs),measured_load=load,util=load/end,
            predicted_share=float(sum(v for v,h in zip(f,m) if h==j)/f.sum()),
            queue_cycles=sum(x['queue_wait'] for x in rs),peak_depth=max([depth(rs,x['task_arrival_time']+1) for x in rs]+[0])))
    loads=[q['measured_load'] for q in queues]
    freq,c=statistics(seq)
    ratio=objective(m,freq,c,nr)[1]
    r.update(max_ecg_load=max(loads),mean_ecg_load=float(np.mean(loads)),load_cv=float(np.std(loads)/np.mean(loads)),
             intra_count=round(ratio*np.triu(c,1).sum()),intra_ratio=ratio)
    links=world.fabric.trace
    for label,inter in [('bg',False),('inter',True)]:
        sub=[x for x in links if (x['link']=='X')==inter]
        r[label+'_payload']=sum(x['bytes'] for x in sub)
        r[label+'_busy']=sum(x['busy'] for x in sub)
        r[label+'_wait']=sum(x['start']-x['ready'] for x in sub)
    r.update(logical_communication_bytes=sum(x['gather']+x['reduction'] for x in rows),
             input_delivery_bytes=0 if d['pre'] else 4096*size,output_collection_bytes=8192*size,
             transactions=len(links),communication_queue_wait=world.fabric.wait,
             communication_backpressure=sum(x['backpressure'] for x in rows),
             dependency=sum(x['dependency'] for x in rows),buffer_wait=sum(x['activation']+x['output'] for x in rows),
             reduction_busy=world.faustats['Reducer'],synchronization=sum(x['sync'] for x in rows),
             fp32_adders=64*nr if d['layout']=='A' else 0,
             scratch=nr*(g-1)*64 if d['layout']=='A' else 0,z_bytes=world.cfg.buffer['z_bytes']*16,
             output_tile_B=64*g if d['layout']=='B' else 64,private_other_bytes=16*(4096+8+128+256),staging=4*2112)
    return r,tokens,queues
