from att_port import *
from expert_port import expert
from framework import EventEngine,Command,MemoryAdapter,GPUAdapter
from contracts import Ledger
from fractions import Fraction
mock=yaml.safe_load((Y.parent/'configs/mock.yaml').read_text())
assert mock['scope']=='MOCK'
class Chain:
    def __init__(self,name):
        self.d=Domain(name);self.name=name
        self.events=[];self.engine=EventEngine(mock['resources'],'MOCK')
        self.gpu=GPUAdapter({(op,'unit'):mock['local_duration_ns'] for op in mock['operators']},'MOCK')
        self.link=MemoryAdapter({r:mock['link'] for r in mock['paths']},'MOCK')
        self.ledger=Ledger();self.t=0;self.versions=[];self.generation=[]
        self.layer=self.step=0
    def record(self,op,device,source,detail,cmd=None):
        d=self.d;key=str(len(self.events));prev=[str(len(self.events)-1)] if self.events else []
        if cmd:
            from dataclasses import replace
            cmd=replace(cmd,duration_ns=Fraction(str(cmd.duration_ns)))
            d.advance(self.t+int(cmd.duration_ns*1000))
        else:cmd=Command({'ATT':'ATT_EXEC','EXP':'EXP_EXEC','controller':'MEM_WRITE' if detail.get('wr') else 'MEM_READ'}[device],
           device,(device,),Fraction(d.now-self.t,1000),op,scope='MOCK')
        self.ledger.book(key,'span',source)
        e=self.engine.issue(key,cmd,prev,[0],self.layer,self.step)
        assert e['start_time_ns']*1000==self.t and e['finish_time_ns']*1000==d.now
        s=d.drain()
        self.events.append(dict(id=key,parents=prev,layer=self.layer,step=self.step,op=op,owner=source,start_ps=self.t,finish_ps=d.now,
              domain='stack0',domain_tick=d.now//d.ck,normal_row=lib.state(0),att_row=lib.state(16),exp_row=lib.state(48),
              normal_version=lib.version(0),refresh=s['refresh'],accepted=s['accepted'],completed=s['completed'],pending=s['pending'],detail=detail))
        self.t=d.now
    def gpu_op(self,name):self.record(name,'GPU','MOCK_GPU',{},self.gpu.execute(name,'unit'))
    def transfer(self,route,size):
        self.record(route,'IO','MOCK_LINK',dict(bytes=size),self.link.transfer(route,[(size,1)],route))
    def normal(self,w):
        r=self.d.single(0,self.layer<<30,w)
        assert r['version']==1
        self.record('Normal WR' if w else 'Normal RD','controller','IDRAM+version',r)
    def att(self,ctx):
        self.gpu_op('QKV');self.transfer('GPU-ATT',32*128*2+4*128*4)
        z,raw=ctx.task(append=True)
        writes=[x for x in raw if x['wr']]
        keys={x['address']:x for x in writes}
        reads=[x for x in raw if x['phase']=='qk' and x['address'] in keys]
        assert writes and reads and all(x['version']==keys[x['address']]['version'] and x['issue_ps']>=keys[x['address']]['visible_ps'] for x in reads)
        assert all(x['visible_ps']<=z['visible_ps'] for x in writes)
        assert z['vtb_bypass']>0 and ctx.dev.buf.active
        past=[x for x in raw if not x['wr'] and x['address'] in self.generation]
        if self.step:
            assert past and all(r['version']>=1 for r in past)
        self.generation.extend(keys)
        self.versions.append(dict(event='VTB_VISIBLE',step=self.step,layer=self.layer,ps=z['visible_ps'],
            active=len(ctx.dev.buf.active),bypass_B=z['vtb_bypass'],K_writes=len(keys),K_consumed=len(reads),previous_K_reads=len(past)))
        self.versions.extend(dict(event='K_WRITE' if x['wr'] else 'K_READ',layer=self.layer,**x) for x in writes+reads+past)
        self.record('ATT append + Run','ATT','ATT inclusive',z)
        ctx.release(False)
        self.transfer('ATT-GPU',32*128*4);self.gpu_op('O')
    def exp(self):
        self.gpu_op('Router-TopK');self.transfer('GPU-EXP',P['hidden']*2)
        z=expert(self.d,[[0]],channel=self.layer)
        self.record('EXP Die','EXP','EXP inclusive',z)
        self.transfer('EXP-GPU',P['hidden']*4);self.gpu_op('Combine')
    def flush(self,ctx):
        a=ctx.dev;m=ctx.mem
        prev=len(m.history);assert a.buf.active
        # ReleaseContext(False) already retained this context between calls.
        a.buf.now=ceil(self.d.now,m.pu)
        a.buf.drain()
        self.d.advance(a.buf.now*m.pu)
        raw=m.history[prev:]
        assert raw and not a.buf.active and all(r['wr'] and r['phase']=='flush' and r['version']==1 for r in raw)
        assert all(r['address'] not in self.generation for r in raw)
        self.versions.extend(dict(event='V_FLUSH',layer=self.layer,**x) for x in raw)
        self.record('VTB drain','ATT','ATT inclusive',dict(writes=len(raw)))
        addr=raw[0]['address'];ret=self.d.batch([(1,addr,False,32)])[0]
        assert ret['version']==1 and ret['issue_ps']>=raw[0]['visible_ps']
        self.versions.append(dict(event='V_READBACK',layer=self.layer,**ret))
        self.record('V readback','ATT','local array',ret)
    def go(self,two_layers):
        d=self.d;ptr=d.handle
        a=Context(d)
        self.normal(True);self.att(a);self.normal(False);self.exp()
        if two_layers:
            self.flush(a)
            self.layer=1;b=Context(d,channel=1)
            self.normal(True);self.att(b);self.normal(False);self.exp();self.flush(b)
        else:
            self.step=1;self.att(a);self.flush(a)
        assert d.handle==ptr==lib.device(b'') and self.engine.validate(len(self.events),serial=True)
        assert d.stats()['refresh']>0 and self.events[-1]['normal_version']==1
        assert [e['op'] for e in self.events if e['op'] in ('Normal WR','Normal RD','EXP Die','ATT append + Run')]==['Normal WR','ATT append + Run','Normal RD','EXP Die']+(['Normal WR','ATT append + Run','Normal RD','EXP Die'] if two_layers else ['ATT append + Run'])
        assert len(self.ledger.owner)==len(self.events)
        return self.events,self.versions
def persistence():
    results={}
    for name,layers in [('token',False),('layer',True),('repeat',False)]:
        chain=Chain('token' if name=='repeat' else name);ev,vs=chain.go(layers)
        if name=='repeat':assert ev==baseline and vs==basev
        else:lines('cross_'+name+'_resource_trace.jsonl',ev)
        if name=='token':
            baseline,basev=ev,vs;lines('kv_append_visibility_trace.jsonl',vs)
        results[name]=dict(events=len(ev),stats=chain.d.drain(),scope='blocking, MOCK_GPU and MOCK_LINK',same_instance=True)
    d=Domain('handoff',log=True)
    i=lib.submit(0,0,0,0,1,32);d.advance(d.ck)
    j=lib.submit(1,d.base[1],0,d.now,2,32)
    assert d.stats()['accepted']==2 and not d.recv(i) and not d.recv(j)
    d.advance(d.ck*100);assert d.recv(i) and d.recv(j)
    assert lib.state(0)==lib.state(16)==0
    before=d.drain();r=d.single(0,32);assert before['ACT']==d.stats()['ACT']
    results['handoff']=dict(two_pending=True,open_row_retained=True,normal_read=r)
    dump('unified_persistent_state_tests.json',dict(status='PASS',tests=results,repeat_equal=True))
    w=getcsv('write_visibility_tests.csv')
    w=[r for r in w if r['source']!='kv_append_visibility_trace.jsonl']
    for case,kind,desc in [('C03','K_WRITE','new K consumed after commit'),('C04','V_FLUSH','VTB bypass separate from array commit'),('C05','V_READBACK','persistence after drain')]:
        rows=[x for x in basev if x['event']==kind]
        w.append(dict(case=case,status='PASS',source='kv_append_visibility_trace.jsonl',check=desc,requests=len(rows),
                      first_generated_ps=min(x['generated_ps'] for x in rows),last_visible_ps=max(x['visible_ps'] for x in rows)))
    table('write_visibility_tests.csv',w)
    t=d.times;periods=[d.ck,M['pu_ps'],PARAM['pu_ps']]
    assert periods==[769,2000,1000]
    for n in [0,1,10**12+1]:
        for a in periods:
            for b in periods:assert 0<=ceil(n*a,b)*b-n*a<b
    dump('unified_clock_validation.json',dict(status='PASS',domain_ps=periods,observed=t,source='IDRAM::m_timing_vals + ATT config.memory + EXP PARAM',exact_ps=True,serial_checks=results['token']['events']))
    rejected=[]
    for source in ['ATT','EXP','GPU']:
        ledger=Ledger();ledger.book(source,'memory','inclusive')
        try:ledger.book(source,'memory','duplicate')
        except ValueError:rejected.append(source)
    assert len(rejected)==3
    dump('double_accounting_validation.json',dict(status='PASS',negative_checks=rejected,spans='serial parent edges equal exact event durations',scope='no calibrated GPU or path',unexpected_duplicates=0))
if __name__=='__main__':persistence()
