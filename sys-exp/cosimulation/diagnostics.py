from contracts import *
from dataclasses import replace
def memory():
    out=[]
    for name,count,step in [('single',1,32),('ordered',8,32),('native_pressure',96,32),('conflict',8,1024),('banks',4,1<<24),('channels',4,1<<30)]:
        b=Backend(NORMAL,96);n=b.n;b.parents[name]=0
        qs=[request(i,name,'GPU_MEMORY_READ',i*step,0) for i in range(count)]
        ans=b.batch(qs)
        assert len(ans)==len(set(n.completed))==count and not b.waiting
        assert all(n.rows[i]['complete']>=n.rows[i]['depart'] for i in ans)
        if name=='native_pressure':assert n.rejected
        if name=='conflict':assert any(x['command']=='PRE' for x in n.commands)
        out.append(dict(case=name,status='PASS',**b.get_resource_statistics()))
        dump('logs/'+name+'.json',dict(rows=n.rows,commands=n.commands,refusals=n.rejected))
        n.close()
    table('hbm_requests.csv',out)
    errors=[]
    b=Backend(NORMAL,1);b.parents['q']=100
    q=request(1,'q','GPU_MEMORY_READ',0,100)
    for bad in [replace(q,address=-1),replace(q,address=2**34),replace(q,address=7),replace(q,arrival_time=99),
                replace(q,destination_device=ATT),replace(q,bank_id=1),replace(q,request_type='ATT_QUERY_WRITE'),
                request(1,'q','EXP_WEIGHT_READ',0,100)]:
        try:b.submit_request(bad)
        except ValueError as e:errors.append(str(e))
    assert len(errors)==8
    b.advance_time(100);assert b.submit_request(q)
    assert not b.submit_request(replace(q,request_id=2))
    b.n.close()
    dump('logs/invalid.json',dict(rejected=errors,explicit_teardown_pending=list(b.waiting),ingress_refusal=b.refused))
def pressure():
    rows=[]
    # Diagnostic consumer with one beat per tick, finite credits. No physical calibration.
    for mode in ['reference','fixed','intermittent','congestion','backpressure']:
        limit=2 if mode=='backpressure' else 8
        t=issued=stall=peak=blocked=0;live={};ret=set();used=[]
        while len(used)<64:
            while issued<64 and len(live)<limit:
                delta={'reference':0,'fixed':9,'intermittent':12*(issued%5==0),'congestion':issued*2,'backpressure':6}[mode]
                live[issued]=t+delta;issued+=1
            peak=max(peak,len(live))
            blocked+=issued<64 and len(live)==limit
            for i,due in live.items():
                if due==t:
                    assert i not in ret
                    ret.add(i)
            i=len(used)
            if i in ret:
                assert t>=live.pop(i);used.append(i)
            else:stall+=1
            t+=1
        assert list(range(64))==used and len(ret)==64 and peak<=limit and t==stall+64
        if mode!='reference':assert t>64
        rows.append(dict(mode=mode,fixture='synthetic credit consumer, ticks',limit=limit,peak=peak,refused_ticks=blocked,
                         busy=64,generated=issued,completed=len(ret),stall=stall,finish=t,status='PASS'))
    dump('backpressure_validation.json',dict(injection=rows,scope='unit only, see separate ATT/EXP records',native=read('logs/invalid.json')))
    dump('buffer_validation.json',dict(unit=rows,physical_validation=False))
if __name__=='__main__':memory();pressure()
