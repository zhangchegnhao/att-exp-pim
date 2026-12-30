from contracts import *
def verify():
    b=Backend(NORMAL,96);n=b.n
    b.parents.update(first=0,second=0,after=0)
    qs=[request(i,'first' if i==0 else 'second','GPU_MEMORY_READ',i*32,0) for i in range(2)]
    assert b.submit_request(qs[0])
    n.tick(1)
    assert b.submit_request(qs[1]) and len(b.waiting)==2
    n.tick(n.rl+100)
    assert len(list(b.poll_completed_requests()))==2
    assert Counter(x['command'] for x in n.commands)==dict(ACT=1,RD=2)
    n.tick(n.ref)
    assert any(x['command']=='REFab' for x in n.commands)
    b.parents['after']=n.time*n.ck
    b.batch([request(2,'after','GPU_MEMORY_READ',0,n.time*n.ck)])
    assert sum(x['command']=='ACT' for x in n.commands)==2
    assert not b.waiting
    n.close()
    dump('persistent_state_tests.json',dict(normal='PASS',cross_task_outstanding=2,commands=n.commands,
          requests=n.rows,shared_all_devices=False,refresh_interval=n.ref))
    scopes=['Channel','Controller','CommandBus','DataBus','TSV','Bank']
    results=[]
    for resource in scopes:
        engine=EventEngine([resource],'TEST')
        for i in range(2):
            cmd=Command('MEM_READ',NORMAL,(resource,),Fraction(n.rows[i]['complete']*n.ck,1000),'resource contention',scope='TEST')
            engine.issue(i,cmd,[],[i],0,0)
        assert engine.validate(2) and engine.events[1]['queue_time_ns']==engine.done[0]>0
        results.append(dict(resource=resource,second_wait_ps=int(engine.done[0]*1000),scope='logical exclusion only',status='PASS'))
    dump('heterogeneous_resource_tests.json',dict(shared=results,permissions=read('logs/invalid.json')))
if __name__=='__main__':verify()
