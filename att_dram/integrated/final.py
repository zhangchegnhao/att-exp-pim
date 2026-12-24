"""Reviewed simulation candidate. The caller supplies its immutable 06 bundle."""
from pathlib import Path
import yaml
from .execution import Device,W as AttDRAMWorkload,hardware,choose,verify,perf_counter_ns
from .model import config,baseline,Run
from .cost import activity,proxy
from .execution import safe,runtime,replace

class FinalDevice(Device):
    def AllocateKVCache(self,plan=None):
        w,h=self.w,self.h
        start=perf_counter_ns()
        self.strategy='resident'
        if plan is None:
            self.strategy='M3'
            if (w.hq==32 and w.dim==128 and w.batch==1 and w.layout=='D' and
                h['supply']=='S0' and h['link']==16 and h['banks']==16 and
                h['max_heads']==8 and h['design']=='R0' and str(w.hkv) in self.keys):
                try:
                    plan=choose(w,h,'Extended',self.table)
                    self.strategy='Extended-M6'
                except ValueError:pass
            if plan is None:
                try:
                    plan=baseline(config(),w,safe(h,w),'M3')
                    plan=replace(plan,schedule=runtime(w,plan,h))
                except ValueError:
                    self.strategy='bounded fallback'
                    plan=choose(w,h)
        super().AllocateKVCache(plan)
        self.placement_ns=perf_counter_ns()-start
        return plan

    def ExecuteAttention(self,numeric=None):
        if numeric and self.phase=='resident':
            if self.w.batch>self.h['stream_limit']:raise ValueError('numeric replay requires admitted cohort')
            z=super().ExecuteAttention()
            sim=Run(self.w,self.plan,self.h,values=numeric(self.w,self.plan),fast=self.fast)
            assert sim.run()['cycles']==z['cycles']
            numeric(self.w,self.plan,sim)
        else:z=super().ExecuteAttention(numeric)
        self.checked=bool(numeric)
        return z

    def ExportPerformanceResult(self):
        out=super().ExportPerformanceResult()
        out.update(strategy=self.strategy,plan=self.plan.info(),elapsed_lifecycle=self.now,drain=getattr(self,'drain',0))
        if self.steps:
            out['cumulative_commands']={k:self.d.stats[k] for k in ('RD','WR','ACT','PRE','REFab','read_bytes','write_bytes')}
        a=activity(self.last,self.w,self.h)
        if self.steps and out['drain']:
            a['background_cycles']+=self.drain
            for k in ('RD','WR','ACT','PRE','REFab'):
                delta=self.d.stats[k]-sum(t['step_'+k] for t in self.steps)
                a[k]+=delta
                a['command_events']+=delta
            a['array_bits']=(a['RD']+a['WR'])*256
            a['vtb_read']+=self.buf.stats['vtb_read_bytes']-sum(z['vtb_read_bytes'] for z in self.steps)
        out.update(activity=a,energy=proxy(a),numeric_replayed=self.checked,
                   energy_boundary='last step plus final drain' if self.steps else 'resident')
        if not self.steps:out['elapsed_lifecycle']=None
        return out

    def ReleaseContext(self,drain=False):
        self.drain=super().ReleaseContext(drain)
        return self.drain

def InitializeAttDRAM(workload,bundle,hardware_budget=None,model_id='W0',**opts):
    f=Path(bundle)
    s=yaml.safe_load((f/'final_att_dram.yaml' if f.is_dir() else f).read_text())
    if s['experiment']!='ATT-EXP-06' or s['hardware']!=hardware():raise ValueError('06 hardware version')
    changes=hardware_budget or {}
    allowed={'controller_budget_B','capacity','uneven','stream_limit'}
    if any(k not in allowed and hardware().get(k)!=v for k,v in changes.items()):
        raise ValueError('unsupported candidate change')
    h={**s['hardware'],**changes}
    if workload.layout!='D':raise ValueError('candidate implements D')
    a=FinalDevice(workload,h,model_id,**opts)
    a.table=s['policy']['entries']
    a.keys=set(q.split('-')[-1] for q in a.table)
    return a
