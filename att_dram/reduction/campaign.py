"""Layered design, paired controls and complete per-request event measurements."""
import json, hashlib
from itertools import product
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from experiments.common import write_csv,write_json
from .model import Model
from .checks import arrivals


def identifier(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:20]


def matrix(s):
    v=s['matrix']
    points={}
    axes=defaultdict(list)
    def add(axis,**kw):
        opt={**s['default'],**kw}
        idx=identifier(opt)
        if idx in points:
            assert opt==points[idx]
        points[idx]=opt
        if idx not in axes[axis]:
            axes[axis].append(idx)
    l,g=v['stress_length'],v['stress_group']
    stress=dict(length=l,group=g)
    designs=v['architectures']
    for d in designs:
        for b in v['participants']:
            add('reduction_architecture',design=d,participants=b)
        for b,h,w in product(v['participants'],v['selection_groups'],v['selection_widths']):
            add('selection_grid',design=d,participants=b,group=h,bus=w,active=min(h,4),length=l)
        add('state_trace_replay',level=2,design=d,participants=4,length=257,arrivals=arrivals(s),
            layout='E',arch='D',gamma='local',queue=s['pipeline']['queue'])
        for arch,layout in [('A','D'),('A','E'),('D','D')]:
            add('layout_reduction_comparison',arch=arch,design=d,layout=layout,**stress)
        for w in v['pch_widths']:
            add('pch_bus_sensitivity',design=d,pch=w,**stress)
        for link in v['links']:
            add('dram_link_sensitivity',design=d,link=link,**stress)
        if d!='R2':
            for lanes in v['srnu_lanes']:
                for h in [4,g]:
                    add('srnu_lane_sensitivity',design=d,srnu=lanes,length=l,group=h)
        add('iso_arithmetic',design=d,srnu=(v['iso_lanes']-8 if d=='R1' else 4 if d=='R2' else v['iso_lanes']),**stress)
        add('iso_exact',design=d,fma=4 if d=='R2' else 3,srnu=8 if d=='R1' else 16,**stress)
        for n,h in product(v['validation_lengths'],[4,g]):
            for profile in [{},v['compact']]:
                add('candidate_validation',design=d,length=n,group=h,**profile)
        for n,h in product(v['validation_lengths'],[4,g]):
            add('candidate_validation',design=d,length=n,group=h,**v['tuned'])
        for n,h,lanes in product([128,l,s['default']['length']],[4,g],v['candidate_lanes']):
            if d=='R3':
                add('tuned_lanes',design=d,length=n,group=h,srnu=lanes,**v['tuned'])
        for f in v['fifo_depths']:
            add('iso_buffer_grid',design=d,remote=min(f,2),fifo=f,pcontexts=f,send=min(f,2),**stress)
        if d in ('R0','R3'):
            for h,lanes,pc in product([4,g],[2,4,8],v['contexts']):
                add('pch_context_validation',design=d,length=l,group=h,srnu=lanes,pcontexts=pc)
        for b in v['bank_counts']:
            for spread in sorted(set([(b+3)//4,min(b,4)])):
                add('scope_cost',design=d,participants=b,spread=spread,length=l)
    for tree in v['topologies']:
        for rule in ('barrier','eager'):
            for a in v['arrivals']:
                add('state_arrival_imbalance',level=1,tree=tree,start_rule=rule,
                    participants=4,group=1,active=1,arrivals=a,length=128)
            for d in ('R2','R3'):
                add('reduction_topology',tree=tree,start_rule=rule,design=d,**stress)
        add('reduction_topology',tree=tree,length=l)
    for rot,priority in product(['fixed','rotate'],v['priorities']):
        for arch in 'AD':
            add('scheduling',arch=arch,root=rot,priority=priority,**stress)
    for w,net in product(v['bg_widths'],v['networks']):
        add('bg_bus_sensitivity',bus=w,network=net,**stress)
    for arb,duplex in product(v['arbitration'],[False,True]):
        add('communication_arbitration',arb=arb,duplex=duplex,**stress)
    for a,priority,d in product('AD',v['priorities'],['R2','R3']):
        add('stream_priority',arch=a,priority=priority,design=d,length=l,streams=4)
    for a,f in product('AD',v['bank_lanes']):
        for d in ['R1','R2','R3']:
            add('bank_fma_sensitivity',arch=a,fma=f,design=d,**stress)
    for d,mode in product(designs,v['gamma_modes']):
        add('gamma_sharing',design=d,gamma_mode=mode,length=s['default']['length'],group=g)
    for active in v['active_heads']:
        for slots in v['slots']:
            add('state_buffer_sensitivity',active=active,remote=slots,**stress)
        for contexts in v['contexts']:
            add('state_buffer_sensitivity',active=active,pcontexts=contexts,**stress)
        add('state_buffer_sensitivity',active=active,reuse_page=True,remote=1,**stress)
    for f in v['fifo_depths']:
        add('state_buffer_sensitivity',fifo=f,**stress)
        add('state_buffer_sensitivity',send=f,**stress)
    for norm in ('division','multiply','fma'):
        for latency in ([s['default']['reciprocal']] if norm=='division' else v['reciprocals']):
            for half in [False,True]:
                add('normalization_performance',norm=norm,reciprocal=latency,fp16_out=half,**stress)
    for n in v['sequence']:
        add('sequence_length_sensitivity',length=n)
    for h in v['groups']:
        for k in (1,v['layer_heads']//h):
            add('attention_type_comparison',group=h,kv_groups=k,active=min(h,4),length=v['layer_length'])
        if h>=8:
            for a,t in product('AD',[4,8]):
                add('t4_t8_reduction',group=h,active=t,arch=a,length=l)
    for streams,pattern in product(v['streams'],v['patterns']):
        for a in 'AD':
            add('multistream_reduction',streams=streams,pattern=pattern,arch=a,participants=4,
                length=v['multistream_length'],gap=v['stagger'] if pattern=='staggered' else 0)
    return points,dict(axes)


def control(opt,s):
    # Reduction hardware is inert. Keep every parameter affecting a local event.
    fields=('arch layout length group kv_groups active streams pattern gap participants spread level arrivals '
            'arb bus duplex link fma hop turnaround aging queue gamma state_width layer kv').split()
    return {**s['default'],**{k:opt[k] for k in fields},'baseline':True}


def run_point(s,opt):
    p=Model(s,opt)
    z=p.run()
    starts={(j.stream,j.base,b.id):j.start for b in p.banks for j in b.plan if j.index==0}
    if opt['baseline']:
        return z,p.local,starts
    return z,p.local,starts,p.final,p.pch_ready,p.bg_ready


def measure(s,points):
    controls={i:control(x,s) for i,x in points.items() if x['level']==3}
    links={i:identifier(x) for i,x in controls.items()}
    tasks={**points,**{links[i]:x for i,x in controls.items()}}
    def load(i):
        x=tasks[i]
        return x['length']*x['group']*x['kv_groups']*x['streams'] if x['level']==3 else 0
    results={}
    with ProcessPoolExecutor(s['matrix']['workers']) as pool:
        jobs={pool.submit(run_point,s,tasks[i]):i for i in sorted(tasks,key=load,reverse=True)}
        for f in as_completed(jobs):
            i=jobs[f]
            try:
                results[i]=f.result()
            except Exception:
                print('Failure',i,tasks[i],flush=True)
                raise
            if len(results)%40==0 or load(i)>100000:
                print(len(results),'/',len(tasks),i,load(i),flush=True)
    return results,links,tasks


def assemble(points,results,links):
    rows={}
    requests,heads,banks=[],[],[]
    for i,x in points.items():
        r,local,starts,final,pch,bg=results[i]
        ctrl=links.get(i)
        base,old,begin=results[ctrl] if ctrl else (max(local.values()),local,starts)
        assert old.keys()==local.keys() and starts.keys()==begin.keys()
        extra=r['T_coupled']-base
        d=[starts[k]-begin[k] for k in starts if k[1]]
        q=[starts[k]-begin[k] for k in starts if k[0] and not k[1]]
        rows[i]=dict(id=i,control_id=ctrl,**x,**r,T_local_only=base,
            Reduction_Tail=r['tail'],Incremental_Reduction_Overhead=extra,
            Reduction_Overhead_Ratio=extra/r['T_coupled'],local_shift=r['T_last_local_state']-base,
            next_head_delay=max(d,default=0),next_request_delay=max(q,default=0),
            overhead_per_head=extra/len(final),contexts=1 if x['arch']=='A' else 2)
        for (key,b),t in local.items():
            stream,_,h,kv=key
            batch=h//min(x['group'],x['active'])*min(x['group'],x['active'])
            k=stream,batch,b
            banks.append(dict(id=i,request=stream,head=h,kv=kv,bank=b,ready=t,uncoupled=old[key,b],
                              start=starts.get(k),uncoupled_start=begin.get(k)))
        for key,t in final.items():
            stream,_,h,kv=key
            times=[v for (k,b),v in local.items() if k==key]
            heads.append(dict(id=i,request=stream,head=h,kv=kv,banks=len(times),first=min(times),last=max(times),
                bg=max((v for (k,g),v in bg.items() if k==key),default=None),pch=pch[key],final=t,tail=t-max(times)))
        for j in range(x['streams']):
            end=max(v for k,v in final.items() if k[0]==j)
            uncoupled=max(v for (k,b),v in old.items() if k[0]==j)
            requests.append(dict(id=i,request=j,arrival=j*x['gap'],completion=end,latency=end-j*x['gap'],
                       local_only=uncoupled,increment=end-uncoupled,pattern=x['pattern'],streams=x['streams'],arch=x['arch']))
    return rows,requests,heads,banks


def traces(s,points,rows,ids,dest):
    for idx,name in enumerate(ids):
        p=Model(s,points[name],trace=True)
        z=p.run()
        assert all(rows[name][k]==v for k,v in z.items())
        tr=dest/'traces'
        events=sorted(p.rows,key=lambda x:x['cycle'])
        for e in events:
            e['id']=name
        if idx:
            write_csv(tr/(p.c.design+'_reduction.csv'),[e for e in events if 'owner' in e])
            continue
        for e in p.d.trace:
            e['id']=name
        write_csv(tr/'dram_commands.csv',p.d.trace)
        write_csv(tr/'joint_events.csv',events)
        for file,ops in [
             ('state_arrival','LOCAL_STATE_READY STATE_DESCRIPTOR_READY BG_STATE_READY PCH_STATE_READY'),
             ('state_transfer','STATE_SEND_REQUEST STATE_TRANSFER_START STATE_TRANSFER_COMPLETE STATE_QUEUE_WAIT STATE_RECEIVE'),
             ('gamma_request','GAMMA_REQUEST GAMMA_READY GAMMA_PACKET LOCAL_GAMMA_PACKET REDUCTION_EXP GAMMA_EXP SCALAR_PACKET EXP'),
             ('fma_resource','FMA REDUCTION_FMA_ISSUE REDUCTION_ISSUE REDUCTION_WRITEBACK SMU_START SMU_COMPLETE QK PV'),
             ('state_buffer_lifecycle','CREDIT_ALLOCATE CREDIT_FREE BUFFER PRODUCING LOCAL_STATE_READY SEND_PENDING IN_FLIGHT REMOTE_READY MERGING REDUCED FORWARDED STATE_RELEASE CONTEXT_RELEASE STATE_RECEIVE'),
             ('normalization','PCH_STATE_READY RECIPROCAL NORMALIZATION_START NORMALIZATION_COMPLETE OUTPUT_PACKET FINAL_OUTPUT_READY')]:
            write_csv(tr/(file+'.csv'),[e for e in events if e['event'] in ops.split()])
        for level in ['bg','pch']:
            write_csv(tr/(level+'_reduction.csv'),[e for e in events if e.get('level')==level or e['event']==level.upper()+'_STATE_READY'])


def collect(s,dest):
    points,axes=matrix(s)
    raw=dest/'raw'
    results,links,tasks=measure(s,points)
    rows,req,head,bank=assemble(points,results,links)
    write_json(raw/'point_inputs.json',tasks)
    write_json(raw/'axes.json',axes)
    for name,data in [('request_completion',req),('head_completion',head),('bank_completion',bank),('reduction_performance',rows.values())]:
        write_csv(raw/(name+'.csv'),data)
    ids=[i for d in ['R3','R0','R1','R2'] for i in axes['selection_grid'] if points[i]['design']==d and
         points[i]['participants']==16 and points[i]['group']==8 and points[i]['bus']==128]
    assert len(ids)==4
    traces(s,points,rows,ids,dest)
    return rows,axes
