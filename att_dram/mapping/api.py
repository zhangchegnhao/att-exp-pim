"""Deployment and execution API. Host ns and modeled PU cycles are distinct."""
from dataclasses import asdict,replace
from pathlib import Path
from time import perf_counter_ns
import csv,json,yaml
from att_dram.memory.settings import BASE
from att_dram.microarchitecture.model import ceil
from .policy import Costs,candidates,phase4,baseline,runtime
from .engine import Execution
from .resources import hardware
from .placement import deploy,AttentionWorkload,MappingPlan

DEFAULT=BASE/'configs/mapping_validation.yaml'


def settings(path=DEFAULT):
    return {**phase4(),**yaml.safe_load(Path(path).read_text())}


def SelectMapping(workload,physical_topology,kv_residency,hardware_budget,supply_profile,reduction_profile):
    """Profiles may be paths (supply.csv, model.json) or decoded rows/dict."""
    s=settings()
    w=workload
    hw={**s['hardware'],**hardware_budget,**physical_topology}
    if isinstance(supply_profile,(str,Path)):
        with Path(supply_profile).open() as f:supply_profile=list(csv.DictReader(f))
    if isinstance(reduction_profile,(str,Path)):
        reduction_profile=json.loads(Path(reduction_profile).read_text())
    costs=Costs(s,supply_profile,False)
    costs.coef=reduction_profile['coefficients']
    costs.red={tuple(row['key']):row['values'] for row in reduction_profile['reduction']}
    start=perf_counter_ns()
    pool,_=candidates(s,w,hw,resident=kv_residency)
    try:
        features=[costs.features(w,p,hw) for p in pool]
        i,_=costs.choose(w,hw,pool,features)
        p=pool[i]
    except KeyError as e:
        if 'offline reduction table' not in str(e):raise
        p=min(pool,key=lambda z:(-z.mode,abs(z.n-max(1,hw['banks']//w.hkv))))
    if kv_residency:
        p=replace(p,schedule=runtime(w,p,hw))
        assert set(kv_residency.extents)<=set(p.extents)
    return replace(p,overhead_ns=perf_counter_ns()-start)


def execute(s,w,p,hw,trace=False):
    if not p.extents or deploy(w,p,hw).extents!=p.extents:
        raise ValueError('incomplete page table')
    resources=hardware(s,w,p,hw)
    sim=Execution(s,w,p,hw,trace=trace)
    z=sim.run()
    ctrl=Execution(s,w,p,hw,baseline=True).run()
    control=ceil(resources['meta_B'],hw['control_Bpc'])
    z.update(local_only=ctrl,increment=z['cycles']-ctrl,local_shift=z['T_last_local_state']-ctrl,
        overhead_ratio=(z['cycles']-ctrl)/z['cycles'],descriptor_cycles=control,with_descriptor=z['cycles']+control,
        command_util=z['commands']*sim.d.ck/(sim.d.pu*z['cycles']),
        supply_util=sim.d.stats['link_ps']/(len(sim.d.paths)*sim.d.pu*z['cycles']),
        functional='identity_coverage_credit_checked')
    assert z['increment']==z['tail']+z['local_shift']
    if trace:return z,resources,sim
    return z,resources,sim.requests,sim.loads


def ExecuteMapping(workload,MappingPlan,resolved_hardware_config):
    s=settings()
    hw=dict(s['hardware'],**resolved_hardware_config)
    z,hwres,req,loads=execute(s,workload,MappingPlan,hw)
    return dict(metrics=z,requests=req,bank_load=loads,resources=hwres,host_ns=MappingPlan.overhead_ns,
                validation=dict(structural=True,numeric='see matched functional_regression cases'))
