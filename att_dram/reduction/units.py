"""Clocked gamma requests, finite state ports, FP32 merge and output units."""
from dataclasses import replace
from att_dram.microarchitecture.model import ceil
from .state import State


class Units:
    def port(self,t,node,name,size):
        c=self.c
        if node<16:
            res=self.banks[node].resources
        else:
            res=self.ports[node]
        a=max(t,res[name])
        self.m['port_wait']+=a-t
        self.m['state_port_bytes']+=size
        res[name]=a+ceil(size,c.state_width)
        return res[name]+c.port_latency

    def gamma_start(self,t,node,x,y,ready,level,scalar=False):
        c=self.c
        if c.ideal_gamma:
            ready(t)
            return
        assert x.desc.key==y.desc.key and not x.desc.coverage&y.desc.coverage
        g=node//4 if node<16 else node-16 if node<20 else y.desc.bg
        target=20 if c.gamma_mode=='pch' else 16+g
        new=c.gamma_mode in ('dedicated','pch')
        if c.gamma_mode=='dedicated' and node==20:
            target=20
        pool=self.gcredits[target]
        self.emit(t,'GAMMA_REQUEST',x,src=node,dst=target,level=level,partner_version=y.desc.version)
        def begin(now,slot):
            def finish(time):
                self.ranges['gamma'].append((t,time))
                self.m['gamma_latency']+=time-t
                self.emit(time,'GAMMA_READY',x,src=node,level=level)
                pool.put(time,slot)
                ready(time)
            def compute(time):
                exp=self.groups[g].bg
                start=max(time,self.exp[target] if new else exp.exp)
                if new:
                    self.exp[target]=start+c.exp_ii
                else:
                    exp.exp=start+c.exp_ii
                self.m['exp_wait']+=start-time
                self.m['cross_exp']+=1
                self.emit(start,'REDUCTION_EXP',x,src=target,duration=c.exp_ii,level=level)
                self.at(start+c.exp_latency,self.net.message,self.net.route(target,node,False),
                        'gamma',4,x,finish)
            high=self.port(now,node,'state_r',4)
            low=now if scalar else self.port(now,node,'rx_r',4)
            when=max(high,low)+c.compare
            self.at(when,self.net.message,self.net.route(node,target,False),'gamma',4,x,compute)
        def acquire(now):
            pool.get(now,begin)
        if scalar:
            self.at(self.port(t,y.node,'state_r',4),self.net.message,self.net.route(y.node,node,False),'scalar',4,y,acquire)
        else:
            acquire(t)

    def pair(self,t,x,y,level,cb,distributed):
        """A reduction holds the accumulator in place. Only the incoming slot is freed."""
        c=self.c
        assert x.live and y.live and (not distributed or x.node!=y.node)
        desc=x.desc.join(y.desc)
        root=x.node
        self.emit(t,'REDUCTION_TASK_READY',x,level=level,src=y.node,dst=root,partner_version=y.desc.version)
        self.m['partner_wait']+=abs(x.time-y.time)
        self.m[level+'_merges']+=1
        self.first_reduce=min(self.first_reduce,t)
        # Coverage describes the assigned shard, including masked tokens.
        # Empty-mass inputs still retire that shard, with no exponent or FMA.
        bypass=self.values is not None and (not x.data.l.any() or not y.data.l.any())
        early=c.gamma_mode=='early' and distributed and not bypass
        flags=set()
        def go(now,what):
            assert what not in flags
            flags.add(what)
            if len(flags)<2:
                return
            self.m['merge_gamma_wait']+=max(0,now-arrival[0])
            def execute(time):
                assert x.live and remote[0].live
                self.m['root_wait']+=time-now
                res=self.banks[root].resources if root<16 else self.ports[root]
                a=max(time,res['state_r'],res['state_w'],res['rx_r'],self.fma_until[root])
                self.m[level+'_queue_wait']+=a-time
                lanes=c.fma if root<16 else c.bg_lanes if root<20 else c.srnu
                count=self.hw.dim+1
                beats=ceil(count,min(lanes,c.state_width//4))
                assert count<=beats*lanes
                res['state_r']=res['rx_r']=a+beats
                issue=a+c.port_latency
                write=issue+c.fma_latency
                res['state_w']=write+beats
                end=write+beats+c.port_latency+1
                self.fma_until[root]=end
                self.emit(a,'MERGING',x,level=level,src=root)
                self.emit(a,'REDUCTION_ISSUE',x,level=level,src=root,duration=end-a)
                self.emit(issue,'REDUCTION_FMA_ISSUE',x,level=level,duration=beats,ops=count,src=root)
                self.emit(write,'REDUCTION_WRITEBACK',x,level=level,duration=beats,src=root)
                self.ranges[level].append((a,end))
                self.by_node[root].append((a,end))
                self.m[level+'_service']+=end-a
                self.m['bank_ops' if root<16 else 'bg_ops' if root<20 else 'pch_ops']+=count
                self.m['state_port_bytes']+=3*self.size
                def finish(now):
                    z=remote[0]
                    assert x.live and z.live and desc==x.desc.join(z.desc)
                    merged=State(desc,root,now,x.release,max(x.depth,z.depth)+1)
                    if self.values is not None:
                        from att_dram.functional.smu import merge
                        merged.data=merge(x.data,z.data,lanes)
                    x.live=False
                    z.free(self,now)
                    self.emit(now,'REDUCED',merged,src=root,level=level)
                    self.emit(now,'REDUCTION_COMPLETE',merged,src=root,level=level)
                    if root<16:
                        b=self.banks[root]
                        b.remote_busy=False
                        b.wake(now)
                    cb(now,merged)
                self.at(end,finish)
            if root<16:
                b=self.banks[root]
                b.remote_queue.append(execute)
                b.wake(now)
            else:
                execute(now)
        def gamma_done(now):
            go(now,'gamma')
        arrival=[t]
        remote=[y]
        def receive(now,z):
            remote[0]=z
            arrival[0]=now
            if bypass:
                self.m['empty_bypass']+=1
                end=now
                data=x.data
                if not data.l.any() and z.data.l.any():
                    data=z.data
                    end=self.port(self.port(now,root,'rx_r',self.size),root,'state_w',self.size)
                def retire(time):
                    x.live=False
                    z.free(self,time)
                    merged=State(desc,root,time,x.release,max(x.depth,z.depth)+1,data=data)
                    self.emit(time,'EMPTY_BYPASS',merged,level=level)
                    cb(time,merged)
                self.at(end,retire)
                return
            go(now,'state')
            if not early:
                self.gamma_start(now,root,x,z,gamma_done,level)
        if distributed:
            def slot(now,i):
                def got(time):
                    def release(end):
                        self.remote[root].put(end,i)
                        if c.reuse_page:
                            self.banks[root].borrowed=False
                            self.banks[root].wake(end)
                    z=State(replace(y.desc,address=i*self.size),root,time,release,y.depth,data=y.data)
                    self.emit(time,'REMOTE_READY',z,src=root,slot=i)
                    receive(time,z)
                if early:
                    self.gamma_start(now,root,x,y,gamma_done,level,True)
                self.net.transfer(now,y,root,got)
            self.receive_slot(t,root,slot)
        else:
            receive(t,y)

    def normalize(self,t,x):
        c=self.c
        key=x.desc.key
        assert x.live and x.node==20 and x.desc.coverage==self.expected[key] and key not in self.final
        self.emit(t,'PCH_STATE_READY',x,src=20)
        self.pch_ready[key]=t
        def start(now,i):
            n=self.hw.dim
            a=self.port(now,20,'state_r',4)
            if c.norm=='division':
                first=max(a,self.vector)
                beats=n*c.div_ii
                self.vector=first+beats
                end=self.vector-c.div_ii+c.div_latency
                self.m['div_ops']+=n
            else:
                recip=max(a,self.recip)
                self.recip=recip+c.rec_ii
                self.m['rec_ops']+=1
                self.emit(recip,'RECIPROCAL',x,duration=c.reciprocal)
                share=c.norm=='fma'
                assert not share or c.design!='R2'
                avail=self.fma_until[20] if share else self.vector
                first=max(recip+c.reciprocal,avail,self.ports[20]['state_r'])
                beats=ceil(n,min(c.srnu if share else c.norm_lanes,c.state_width//4))
                end=first+beats+(c.fma_latency if share else c.mul_latency)
                if share:
                    self.fma_until[20]=end
                    self.m['pch_ops']+=n
                else:
                    self.vector=first+beats
                    self.m['mul_ops']+=n
            self.ports[20]['state_r']=first+beats
            self.m['state_port_bytes']+=n*4
            if c.fp16_out:
                end=max(end,self.conversion)+ceil(n,c.convert_width)+c.convert_latency
                self.conversion=end
            size=n*(2 if c.fp16_out else 4)
            end=self.port(end,20,'out_w',size)
            self.m['norm_wait']+=first-t
            self.emit(now,'NORMALIZATION_START',x,duration=end-now)
            self.emit(end,'NORMALIZATION_COMPLETE',x)
            self.m['norm_service']+=end-now
            self.ranges['norm'].append((now,end))
            def send(time):
                x.free(self,time)
                def done(time):
                    assert key not in self.final
                    self.final[key]=time
                    self.out.put(time,i)
                    self.emit(time,'FINAL_OUTPUT_READY',x,src=20)
                    if self.values is not None:
                        from att_dram.functional.srnu import normalize
                        v=x.data
                        out=(normalize(v) if c.norm=='division' else
                             v.o*v.l.masked_fill(v.l==0,1).reciprocal().unsqueeze(-1))
                        self.results[key]=out.half() if c.fp16_out else out
                self.net.bus('output.0',c.output_bus).offer(time,'output',size,20,21,x,done)
            self.at(end,send)
        self.out.get(t,start)
