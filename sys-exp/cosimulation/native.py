import os, json, csv, subprocess
from pathlib import Path
from collections import Counter
D,X,T=[Path(os.environ[k]) for k in ('D','X','T')]
def dump(name,obj):
    (D/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda v:v.item(),allow_nan=False)+'\n')
def read(name):return json.loads((D/name).read_text())
def table(name,rows):
    with (D/name).open('w') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader(); w.writerows(rows)
def lines(name,events):
    with (D/name).open('w') as f:
        for e in events:f.write(json.dumps(e,separators=(',',':'))+'\n')
def ceil(t,k):return -(-t//k)
class Native:
    def __init__(self,kind='hbm'):
        self.p=subprocess.Popen([T/kind,X/'ddr.yaml' if kind=='ddr' else D/'orig/attacc_bank.yaml'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.ck,self.ref,self.rl=map(int,self.reply('K')[1:])
        self.time=0; self.rows={}; self.commands=[]; self.rejected=[]; self.completed=[]
        self.burst=64 if kind=='ddr' else 32
    def reply(self,key):
        while True:
            line=self.p.stdout.readline()
            if not line:raise RuntimeError(self.p.wait())
            a=line.split()
            if a[0]==key:return a
            if a[0]=='C':
                self.commands.append(dict(tick=int(a[1]),id=int(a[2]),command=a[3],vector=list(map(int,a[4:]))))
            elif a[0] in ('W','R'):
                i=int(a[2]);r=self.rows[i]
                assert 'complete' not in r and r['write']==(a[0]=='W')
                r.update(complete=int(a[1]),source='WR+nCWL+nBL' if r['write'] else 'native_callback',
                         depart=int(a[3]) if not r['write'] else None)
                self.completed.append(i)
            else:raise ValueError(line)
    def send(self,i,addr,wr,parent,arrival):
        assert i not in self.rows and arrival<=self.time
        print('S',i,addr,int(wr),file=self.p.stdin,flush=True)
        if self.reply('S')[-1]=='0':
            self.rejected.append(dict(tick=self.time,id=i,parent=parent));return False
        self.rows[i]=dict(id=i,parent=parent,address=addr,write=wr,submit=arrival,accept=self.time)
        return True
    def tick(self,n=1):
        if n<=0:return
        print('T',n,file=self.p.stdin,flush=True)
        self.time+=n
        assert int(self.reply('T')[1])==self.time
    def close(self):
        self.p.stdin.close()
        assert self.p.wait(timeout=10)==0
    def stats(self):
        c=Counter(x['command'] for x in self.commands)
        r=list(self.rows.values()); done=[x for x in r if 'complete' in x]
        issues={e['id']:e['tick'] for e in self.commands if e['command'] in ('RD','WR')}
        lat=[x['complete']-x['submit'] for x in done]
        return dict(tCK_ps=self.ck,generated=len(r),accepted=len(r),rejected_attempts=len(self.rejected),completed=len(done),
                pending=len(r)-len(done),reads=sum(not x['write'] for x in r),writes=sum(x['write'] for x in r),
                internal=0,logical_B=len(r)*self.burst,physical_B=(c['RD']+c['WR'])*self.burst,
                **{k:c[k] for k in ['ACT','PRE','RD','WR']},pim_commands=0,
                queue_to_cas_ticks=sum(issues[x['id']]-x['accept'] for x in r if x['id'] in issues),
                mean_latency_ticks=sum(lat)/len(lat) if lat else None,last_tick=max((x['complete'] for x in done),default=None),
                hits='N/A',misses='N/A',conflicts='N/A',bank_busy='N/A',channel_busy='N/A')
def smoke():
    out=[];trace=[]
    for case,count,step,serial in [('sequential',8,64,True),('hit',8,0,True),('conflict',8,8192,True),
       ('banks',4,1<<29,False),('same_channel',16,64,False),('channels',2,1<<33,False),
       ('mixed',8,64,False),('saturation',96,64,False)]:
        n=Native('ddr');i=0;first={}
        while len(n.completed)<count:
            while i<count and (not serial or len(n.completed)==i):
                first.setdefault(i,n.time)
                if not n.send(i,i*step,case=='mixed' and bool(i%2),case,first[i]):break
                i+=1
            n.tick()
            assert n.time<10000
        n.close(); s=n.stats()
        assert len(set(n.completed))==count and s['RD']+s['WR']==count
        if case=='saturation':assert n.rejected
        if case=='conflict':assert s['PRE']==7
        if case=='hit':assert s['ACT']==1
        out.append(dict(case=case,backend='b7c7027 DDR4_2400R',status='PASS',**s))
        for label,items in [('request',n.rows.values()),('command',n.commands),('reject',n.rejected)]:
            trace.extend(dict(case=case,event=label,**x) for x in items)
    table('ramulator2_smoke_results.csv',out); lines('ramulator2_request_trace.jsonl',trace)
if __name__=='__main__':smoke()
