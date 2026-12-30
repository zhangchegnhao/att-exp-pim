import os,json,csv
from pathlib import Path
from simulate import DieDomain
from core import decode
out=Path(os.environ['OUT2'])
def save(file,obj):(out/file).write_text(json.dumps(obj,indent=2)+'\n')
rows=[]
with (out/'physical_address_mapping.csv').open() as f:
    bybank={int(x['start'])>>24:x for x in csv.DictReader(f) if x['case'] in ('ALL','K6')}
for st in range(6):
    d=DieDomain('probe'+str(st),'reference')
    ops=[];expected=[]
    for i,x in sorted(bybank.items()):
        if i//1024!=st:continue
        local=int(x['start'])%(1<<34);r=decode(local)
        assert 'S'+str(st)+r['bank_uid'][2:]==x['bank_uid'] and int(x['die_id'])==r['die_id']
        port=['Normal','ATT','EXP'].index(x['kind'])
        if port!=2:ops.append((port,local,True,32))
        ops.append((port,local,False,32))
        expected.append((i,port,local))
    reports=d.batch(ops);stats=d.drain()
    assert stats['pending']==0 and stats['completed']==len(ops)==len(reports)
    writes={r['address']:r for r in reports if r['wr']}
    reads={r['address']:r for r in reports if not r['wr']}
    count=[0]*3
    for i,port,a in expected:
        q=reads[a]
        assert q['bank']==i%1024 and q['port']==port
        if port!=2:assert writes[a]['visible_ps']<=q['issue_ps'] and q['version']==1
        count[port]+=1
    assert min(count)>0
    rows.append(dict(stack=st,Normal_RAW=count[0],ATT_RAW=count[1],EXP_reads=count[2],completed=len(ops),pending=0))
ver=json.loads((out/'regression/limited_persistence.json').read_text())['versions']
assert {'K_WRITE','V_FLUSH','V_READBACK'}<={r['event'] for r in ver} and ver[-1]['version']==1
save('stack_probes.json',rows)
assert json.loads((out/'address_alias_validation.json').read_text())['status']=='PASS'
save('multi_stack_interface_validation.json',dict(MULTI_STACK_ADDRESS_MAPPING='VALIDATED',MULTI_STACK_TIMING_EXECUTION='NOT_VALIDATED',fabric='BLOCKED_UNCALIBRATED',diagnostic='six sequential reset domains; one mapped address per occupied K6 bank; version only',completed=sum(x['completed'] for x in rows),persistence='K_WRITE + V_FLUSH + V_READBACK, separate 1B regression'))
