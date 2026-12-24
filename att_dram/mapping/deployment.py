"""Deployment entry point. Frozen residency always has priority over a new plan."""
from dataclasses import replace
from time import perf_counter_ns
import json
from pathlib import Path
from .api import AttentionWorkload,MappingPlan,ExecuteMapping,settings,SelectMapping as search
from .policy import fixed,baseline,runtime
from .placement import deploy


def SelectMapping(workload,physical_topology,kv_residency,hardware_budget,supply_profile,reduction_profile):
    w=workload
    s=settings()
    hw={**s['hardware'],**hardware_budget,**physical_topology}
    if hw.get('selector','M6')=='Proposed':
        return search(w,physical_topology,kv_residency,hardware_budget,supply_profile,reduction_profile)
    if hw.get('selector','M6')!='M6':
        raise ValueError('unknown mapping selector')
    if isinstance(reduction_profile,(str,Path)):
        reduction_profile=json.loads(Path(reduction_profile).read_text())
    static=reduction_profile['static']
    start=perf_counter_ns()
    if kv_residency is not None:
        if not kv_residency.extents:raise ValueError('missing resident page table')
        p=replace(kv_residency,schedule=runtime(w,kv_residency,hw))
        p=deploy(w,p,hw,kv_residency)
        assert set(kv_residency.extents)<=set(p.extents)
    else:
        x=static.get(str(w.hkv))
        on_grid=(w.hq==32 and w.dim==128 and w.batch==1 and w.length in (128,512)
                 and w.layout=='D' and hw['supply']=='S0' and hw['link']==16 and hw['banks']==16
                 and hw['max_heads']==8 and hw['design']=='R0' and x)
        try:
            if on_grid:p=fixed(w,hw,x['n'],x['mode'],x['bg'])
            else:p=baseline(s,w,hw,'M3')
        except ValueError:
            try:p=baseline(s,w,hw,'M3')
            except ValueError:
                p=search(w,physical_topology,None,hardware_budget,supply_profile,reduction_profile)
        p=replace(p,schedule=runtime(w,p,hw))
    return replace(p,overhead_ns=perf_counter_ns()-start)
