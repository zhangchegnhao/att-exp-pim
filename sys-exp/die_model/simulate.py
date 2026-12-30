from collections import defaultdict
from core import *
from att_port import Context
from expert_port import expert
from base import load,o,sc,timing,atypes,out,save,bank,page
import sys
conf=load(o/'heterogeneous_hardware_baseline.yaml')
assert conf['architecture']=='B' and cfg==conf['topology']
class DieDomain(Domain):
    def __init__(self,label,name,flags=None,log=False,top='candidate'):
        spec=conf['scenarios'][name]
        opts=flags if flags is not None else spec
        self.bounds=spec['bank_limits_B']
        self.opts={k:opts[k] for k in timing()}
        super().__init__(label,top,log=log)
        assert self.times==conf['timing']
        lib.limits((I*11)(*self.bounds,*self.opts.values()))
def boundary():
    totals=[]
    for name in sc:
        d=DieDomain('boundary',name)
        ops=[]
        for b in range(1024):
            p=owner(b//16);end=(b<<24)+d.bounds[p]
            assert lib.submit(p,end,0,0,0,32)==-1
            assert lib.submit(p,(b<<24)+bank-32,0,0,0,32)==-1
            ops.append((p,end-32,False,32))
        a=d.batch(ops)
        assert len({r['bank'] for r in a})==1024
        s=d.drain()
        for port in (0,1):
            addr=d.base[port]+d.bounds[port]-32
            w,r=d.batch([(port,addr,True,32),(port,addr,False,32)])
            assert w['visible_ps']<=r['issue_ps'] and r['version']==1
        totals.append(dict(scenario=name,valid=1024,rejected=2048,RAW=2,stats=d.drain()))
    save('capacity_validation_results.json',dict(status='PASS',cases=totals,unit='request'))
def run_pu():
    data=[]
    for name,tag,opt in [(n,n,None) for n in sc]+[('reference','base',timing()),('reference','S0_8',timing(s0=8)),('reference','BG1',timing(grants=1)),('reference','II4',timing(ii=4)),('reference','BG_gap',timing(bg_gap=4))]:
        labels=['ATT','EXP'] if tag not in ('S0_8','BG1') else ['ATT' if tag=='S0_8' else 'EXP']
        for label in labels:
            d=DieDomain(label+'_'+tag,name,opt)
            if label=='ATT':
                z,raw=Context(d).task()
                wait=z['memory_wait'];busy=z['issue_cycles'];fifo=z['fifo_peak'];unit='entries';queue=z['fifo_wait']
                assert z['macs']==1048576
            else:
                z=expert(d,[[0]])
                wait=z['weight_supply_stall_cycles'];busy=z['mac_busy_cycles'];fifo=z['allocated_peak_bytes'];unit='bytes';queue=z['queue_full_cycles']
                assert z['macs']==4718592 and z['returned']==294912 and fifo<=256
            st=d.drain();assert st['external_B']==0
            if tag=='base':assert z['cycles']==(34233 if label=='ATT' else 239650)
            if tag=='S0_8':assert z['cycles']==52614
            if tag=='BG1':assert z['cycles']==654507
            data.append(dict(device=label,config=tag,cycles=z['cycles'],stall=wait,busy=busy,fifo=fifo,fifo_unit=unit,buffer_wait=queue,
                 macs=z['macs'],GBs=st['internal_B']*1000/d.now,**d.opts,**st))
            print(label,tag,z['cycles'],flush=True)
    out('pu_closed_loop.csv',data)
    # All eight channel slices execute original backends sequentially on a persistent device.
    for device in ['ATT','EXP']:
        d=DieDomain('serial_'+device,'reference')
        rows=[]
        for i in range(8):
            if device=='ATT':
                z,r=Context(d,channel=i).task()
                assert all(x['address']>>30==i for x in r)
            else:
                z=expert(d,[[0]],channel=i)
            rows.append(dict(device=device,channel=i,slice_id=4*i+(1 if device=='ATT' else 3),cycles=z['cycles'],finish_ps=d.now,refresh=d.stats()['refresh']))
        out('eight_slice_'+device+'.csv',rows)
    d=DieDomain('four_ecg','reference')
    for name,seq in [('two',[[0],[0]]),('four',[[0,1,2,3]])]:
        z=expert(d,seq)
        assert z['tasks']==len(seq[0])*len(seq) and z['returned']==z['tasks']*294912
        if name=='four':assert z['workers']==16 and z['ecgs']==4
        save(name+'_expert.json',z)
    # Re-run original 1A blocking chain with limited ports and capacities.
    import system_run
    system_run.Domain=lambda label,**kw:DieDomain(label,'reference',**kw)
    chain=system_run.Chain('limited')
    ev,v=chain.go(False)
    save('limited_persistence.json',dict(status='PASS',events=ev,versions=v,stats=chain.d.drain()))
def traffic():
    results=[]
    for name in sc:
        for port in [1,2]:
            for size in (1,4,16,128):
                reps=8192 if port==2 else 2048
                d=DieDomain('bulk',name)
                bases=[d.base[port]+((b//16)<<30)+((b%16)<<24) for b in range(size)]
                # Stream equal-length columns in rounds. Inject all available heads fairly across channels.
                lib.stream_probe.restype=L
                elapsed=lib.stream_probe(port,size,reps,(L*size)(*bases))
                st=d.drain()
                assert st['external_B']==0 and size*reps==st['completed'] and st['refresh']>0
                results.append(dict(device=atypes[port],scenario=name,banks=size,level={1:'Bank',4:'BG',16:'Slice',128:'Die'}[size],
                    peak_GBs=(8*math.ceil(size/16) if port==1 else 32*size),
                    constrained_port_ceiling_GBs=(d.opts['s0']/2*math.ceil(size/16) if port==1 else 32*min(size,math.ceil(size/4)*d.opts['grants'])),
                    observed_GBs=st['internal_B']*1000/elapsed,elapsed_ps=elapsed,**st))
                print(name,port,size,results[-1]['observed_GBs'],flush=True)
    for kind in atypes[1:]:out(kind.lower()+'_bandwidth_budget.csv',[r for r in results if r['device']==kind])
def diagnostic():
    ca=[]
    for split in [0,1]:
        for kind in ['independent','shared','candidate']:
            d=DieDomain(f'cmd{split}_{kind}','reference',timing(split=split),True,kind)
            # Normal stream across both ranks of type Normal; independent, shared, and mixed CA.
            ops=[(i,d.base[i]+((k%16)<<24)+((k//16)<<10),False,32) for k in range(160) for i in range(3)]
            r=d.batch(ops);st=d.drain()
            assert st['external_B']==5120 and st['internal_B']==10240
            times=defaultdict(set);until=Counter()
            for e in getcsv(d.log):
                if e['resource'] not in ('CA','COLUMN') or e['action']=='WAIT':continue
                key=e['channel'],e['resource'];t=int(e['time_ps'])
                assert t>=until[key];until[key]=int(e['until_ps']);times[e['channel'],t].add(e['resource'])
            paired=sum(len(x)==2 for x in times.values())
            if not split:assert paired==0
            ca.append(dict(topology=kind,split=split,concurrent=paired,elapsed_ps=d.now,**st))
    assert any(x['concurrent'] for x in ca)
    out('ca_timing_sensitivity.csv',ca)
    refresh=[]
    for phase in (0,1):
        d=DieDomain('refresh'+str(phase),'reference',timing(stagger=phase),True)
        d.advance((d.times['nREFI']-4)*d.ck)
        ops=[(i,d.base[i]+(k<<30),i!=2,32) for k in range(8) for i in range(3)]
        wr=d.batch(ops)
        rd=d.batch([(i,a,False,v) for i,a,w,v in ops])
        assert all(q['version']==int(q['port']!=2) and q['issue_ps']>=w['visible_ps'] for q,w in zip(rd,wr))
        d.advance(d.now+600*d.ck)
        st=d.drain()
        assert st['refresh']>=32
        refresh.append(dict(stagger=phase,max_read_ps=max(x['visible_ps'] for x in rd),max_write_ps=max(x['visible_ps'] for x in wr),**st))
    out('refresh_sensitivity.csv',refresh)
    col=[]
    for key,opts in [('legacy',timing()),('II4',timing(ii=4)),('II6',timing(ii=6)),('startup2',timing(setup=2)),('turn11',timing(turn=11)),('BG4',timing(bg_gap=4))]:
        for i in [1,2]:
            d=DieDomain('column','reference',opts)
            ops=[(i,d.base[i]+((k%4)<<24)+32*(k//4),bool(i==1 and k%2),32) for k in range(4096)]
            r=d.batch(ops)
            col.append(dict(config=key,device=atypes[i],elapsed_ps=d.now,GBs=4096*32*1000/d.now,**opts,**d.drain()))
    out('local_column_timing_sensitivity.csv',col)
if __name__=='__main__':
    import math
    for x in sys.argv[1:]:globals()[x]()

