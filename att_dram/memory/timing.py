"""One controlled BG. DRAM deadlines in tCK, local transfers in integer ps."""
from collections import Counter, deque
from att_dram.microarchitecture.model import ceil

FIELDS = ('ACT PRE RD WR REFab hit miss conflict crossings busy_ticks turnarounds '
          'read_bytes write_bytes masked_bytes link_ps refresh_ticks queue_wait_ps').split()


class DRAM:
    def __init__(self,m,trace=None):
        self.m,self.trace = m,trace
        self.ck,self.pu = m['tCK_ps'],m['pu_ps']
        self.width,self.burst,self.row = m['link'],m['burst'],m['row']
        self.service = ceil(self.burst*self.pu,self.width)
        self.limit = min(m['queue'],m['outstanding'])
        self.open = [-1]*m['banks']
        self.act = [0]*m['banks']
        self.pre = [0]*m['banks']
        self.cas = [0]*m['banks']
        self.busy = [0]*m['banks']
        self.cmd = self.nextact = self.read = self.write = self.link = self.lastact = 0
        self.ref = m['nREFI'] if m['refresh'] else 10**30
        self.window = deque(maxlen=4)
        self.inflight = deque()
        self.lastrow = {}
        self.direction = None
        self.stats = Counter()
        self.peak = 0
        self.label = ''
        self.request = 0
        self.last_write = 0

    def emit(self,op,tick,bank,off,**kw):
        if self.trace is not None:
            self.trace.append(dict(phase=self.label,op=op,tick=tick,ps=tick*self.ck,
                bank=bank,offset=off,row=off//self.row,column=off%self.row//self.burst,
                address=bank*self.m['bank_size']+off,**kw))

    def reserve(self,bank,start,end):
        self.stats['busy_ticks'] += max(0,end-max(self.busy[bank],start))
        self.busy[bank] = max(self.busy[bank],end)

    def close(self,b,t):
        m = self.m
        t = max(t,self.cmd,self.pre[b],self.lastact+2)
        self.emit('PRE',t,b,self.open[b]*self.row)
        self.stats['PRE'] += 1
        self.open[b] = -1
        self.cmd = t+1
        self.act[b] = max(self.act[b],t+m['nRP'])
        self.reserve(b,t,t+m['nRP'])
        return t

    def refresh(self,until):
        m = self.m
        while until>=self.ref:
            t = max(self.cmd,self.ref)
            for b,row in enumerate(self.open):
                if row>=0:
                    self.close(b,t)
            t = max(t,self.cmd,max(self.act))
            self.emit('REFab',t,0,0)
            self.stats['REFab'] += 1
            self.cmd = t+m['nRFC']
            self.stats['refresh_ticks'] += self.cmd-self.ref
            for b in range(len(self.open)):
                self.reserve(b,t,self.cmd)
            self.ref += m['nREFI']
            until = max(until,self.cmd)

    def prepare(self,b,off,arrival):
        """Issue row commands ahead of columns, including parallel bank opens."""
        m = self.m
        row = off//self.row
        now = max(self.cmd,arrival)
        self.refresh(now)
        if self.open[b]==row:
            return 'hit'
        status = 'miss'
        if self.open[b]>=0:
            status = 'conflict'
            self.close(b,now)
        t = max(now,self.cmd,self.act[b],self.nextact,
                self.window[0]+m['nFAW'] if len(self.window)==4 else 0)
        self.refresh(t)
        t = max(self.cmd,t)
        self.emit('ACT',t,b,off)
        self.stats['ACT'] += 1
        self.window.append(t)
        self.open[b] = row
        self.lastact = self.cas[b] = t
        self.nextact = t+max(2,m['nRRDL'],m['nRRDS'])
        self.act[b],self.pre[b] = t+m['nRC'],t+m['nRAS']
        self.cmd = t+1
        self.reserve(b,t,t+min(m['nRCDRD'],m['nRCDWR']))
        return status

    def transact(self,b,off,write=False,earliest=0,mask=None,prepared=None):
        """Reserve an entire physical burst. earliest and return time are ps."""
        m,s = self.m,self.stats
        assert 0<=b<len(self.open) and off%self.burst==0 and 0<=off<m['bank_size']
        while self.inflight and self.inflight[0]<=earliest:
            self.inflight.popleft()
        if len(self.inflight)>=self.limit:
            credit = self.inflight.popleft()
            s['queue_wait_ps'] += credit-earliest
            earliest = credit
        self.peak = max(self.peak,len(self.inflight)+1)
        arrival = ceil(earliest,self.ck)
        if self.trace is not None:
            self.emit('request',arrival,b,off,rid=self.request,direction='WR' if write else 'RD')
        result = prepared if prepared and self.open[b]==off//self.row else self.prepare(b,off,arrival)
        delay = (m['nCWL'] if write else m['nCL'])+m['nBL']
        while True:
            t = max(self.cmd,arrival,self.cas[b]+(m['nRCDWR'] if write else m['nRCDRD']),
                    self.write if write else self.read,ceil(self.link,self.ck)-delay)
            if t<self.ref:
                break
            self.refresh(t)
            result = self.prepare(b,off,self.cmd)
        assert self.open[b]==off//self.row and t>=self.cmd
        start = (t+delay)*self.ck
        assert start>=self.link
        self.link = start+self.service
        self.inflight.append(self.link)
        assert len(self.inflight)<=self.limit
        self.cmd = t+1
        op = 'WR' if write else 'RD'
        self.emit(op,t,b,off,rid=self.request,kind=result,start_ps=start,end_ps=self.link,
                  bytes=self.burst,enabled=self.burst if mask is None else mask)
        self.request += 1
        s[op] += 1
        s[result] += 1
        s['link_ps'] += self.service
        s['turnarounds'] += int(self.direction is not None and self.direction!=op)
        self.direction = op
        if self.lastrow.get(b,off//self.row)!=off//self.row:
            s['crossings'] += 1
        self.lastrow[b] = off//self.row
        self.reserve(b,t,t+m['nBL'])
        ccd = max(m['nBL'],m['nCCDL'],m['nCCDS'])
        if write:
            self.write = max(self.write,t+ccd)
            self.read = max(self.read,t+max(ccd,delay+m['nWTRL'],delay+m['nWTRS']))
            self.pre[b] = max(self.pre[b],t+delay+m['nWR'])
            s['write_bytes'] += self.burst
            self.last_write = self.link
            if mask is not None:
                assert 0<mask<=self.burst
                s['masked_bytes'] += self.burst-mask
        else:
            self.read = max(self.read,t+ccd)
            self.write = max(self.write,t+max(ccd,delay+2-m['nCWL']))
            self.pre[b] = max(self.pre[b],t+m['nRTPL'])
            s['read_bytes'] += self.burst
        if m['page']=='close':
            self.close(b,self.cmd)
        return self.link

    def submit(self,requests,earliest,policy=None):
        """Bounded lookahead. Each entry is (bank, aligned offset, write, mask).
        Reordering is only used for independent locations. Ordered hazards fence
        chunks in the caller. Command order may differ from consumer order."""
        if not requests:
            return {}
        policy = policy or self.m['arbitration']
        answer = {}
        for start in range(0,len(requests),self.limit):
            chunk = requests[start:start+self.limit]
            if policy=='row':
                chunk = sorted(chunk,key=lambda x:(self.open[x[0]]!=x[1]//self.row,x[0],x[1]))
            elif policy in ('reads','writes'):
                chunk = sorted(chunk,key=lambda x:x[2]!=(policy=='writes'))
            if len({x[0] for x in chunk})>1 and self.m['page']=='open':
                # Open independent banks early. Each stays reserved up to its first CAS.
                ready = {}
                # Admit the multi-bank window before opening any of its rows.
                # Reserve enough free entries, including all pre-activated banks.
                excess = len(self.inflight)+len(chunk)-self.limit
                if excess>0:
                    admission = max(earliest,self.inflight[excess-1])
                    self.stats['queue_wait_ps'] += (admission-earliest)*len(chunk)
                    earliest = admission
                for b,o,_,_ in chunk:
                    if b not in ready:
                        ready[b] = self.prepare(b,o,ceil(earliest,self.ck))
            else:
                ready = {}
            for b,off,w,mask in chunk:
                answer[b,off,w] = self.transact(b,off,w,earliest,mask,ready.pop(b,None))
        return answer

    def summary(self):
        s = self.stats
        assert s['RD']+s['WR']==s['hit']+s['miss']+s['conflict']
        assert s['read_bytes']==self.burst*s['RD'] and s['write_bytes']==self.burst*s['WR']
        return dict(**{k:s[k] for k in FIELDS},peak_queue=self.peak,
                    hit_rate=s['hit']/max(1,s['RD']+s['WR']),bank_busy_cycles=s['busy_ticks']*self.ck/self.pu,
                    peak_link_bw=self.burst*self.pu/self.service)
