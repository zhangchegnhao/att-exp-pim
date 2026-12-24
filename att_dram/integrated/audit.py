"""Verify a complete ATT-EXP-06 bundle without modifying it."""
import sys,re
from pathlib import Path
from xml.etree import ElementTree
from PIL import Image
from .tables import read,pd,np,sha,restore,verify,ceil,config,BASE
from .final import InitializeAttDRAM,AttDRAMWorkload
from att_dram.experiments.audit import digest

REQUIRED="""overall_performance baseline_comparison architecture_ablation attention_type_comparison
sharing_ratio_sensitivity sequence_length_sensitivity model_workload_comparison workload_provenance
continuous_decode kv_lifecycle_statistics multistream_throughput request_latency fixed_capacity_scaling
provisioned_capacity_scaling t4_t8_comparison kv_layout_comparison reduction_comparison softmax_srnu_sensitivity
bank_scaling supply_sensitivity mac_lane_sensitivity mapping_generalization kv_traffic pipeline_stall_breakdown
hardware_resource_ledger area_breakdown area_sensitivity dram_capacity_model energy_activity_count
energy_breakdown performance_area performance_capacity performance_energy pareto_front functional_regression
calibration architecture_selection""".split()

def validate(d):
    def tab(k):return pd.read_csv(d/'raw'/(k+'.csv'),low_memory=False)
    assert len(REQUIRED)==37
    counts={}
    for path in d.rglob('*.csv'):
        with path.open() as f:n=sum(1 for _ in f)-1
        assert n>0,path
        counts[str(path.relative_to(d))]=n
    assert all('raw/'+k+'.csv' in counts for k in REQUIRED)
    a=tab('all_static')
    assert a.case_id.is_unique and len(a)==1642
    for x in ['useful','pu_busy','bank_util','srnu_util','supply_util','fifo_occupancy','pcontext_occupancy']:
        assert a[x].between(0,1).all(),x
    assert (a.read_bytes>=a.logical_reads).all() and (a.RD*32==a.read_bytes).all()
    assert (a.state_count-a.heads==a.bg_merges+a.pch_merges).all()
    assert (a.state_payload+a.header_bytes+a.padding==a.state_physical).all()
    assert (a.output_physical>=a.heads*a['dim']*4).all()
    assert (a['tail']==a.cycles-a.T_last_local_state).all() and (a.increment==a.cycles-a.local_only).all()
    assert (a.fifo_peak<=a.fifo).all() and (a.pcontext_peak<=a.pcontexts).all()
    assert (a.allocated_B>=a.logical_B).all() and (a.meta_B<=a.controller_budget_B).all()
    b=tab('continuous_decode')
    c=tab('kv_lifecycle_statistics')
    assert (b.step_cycles==b['append']+b.cycles).all()
    assert (b.read_total==b.step_RD*32).all() and (b.write_bytes==b.step_WR*32).all()
    assert (b.length==b.initial+b.step).all()
    assert (b.macs==2*b.hq*b['dim']*b.batch*b.length).all()
    assert (b.visible+b.cycles==b.completion).all()
    assert (c.total==c['append']+c.attention+c.drain).all()
    assert (c.read_bytes==c.RD*32).all() and (c.write_bytes==c.WR*32).all()
    activities=tab('energy_activity_count')
    assert len(activities)==len(a)+len(b)
    for r in c.itertuples():
        q=activities[activities.case_id==r.case_id]
        assert len(q)==r.generated and q.background_cycles.sum()==r.total
        for k in ('ACT','PRE','RD','WR','REFab'):assert q[k].sum()==getattr(r,k)
    idx=a.set_index('case_id')
    unique=0
    for root in [d,d/'supplement']:
        inputs=read(root/'workloads/inputs.json')
        index=pd.read_csv(root/'raw/index.csv')
        unique+=index.timing.nunique()
        for item in index.itertuples():
            spec=inputs[item.id]
            w,p,h=restore(spec)
            verify(w,p,h)
            assert len(p.extents)==w.hkv*sum(ceil(L,32) for L in w.sizes)
            if not spec['steps']:
                r=idx.loc[item.case_id]
                assert r.macs==w.macs and r.heads==w.hq*w.batch
                assert r.local_merges+r.state_count==w.hq*sum(ceil(L,32) for L in w.sizes)
            else:
                key=spec['timing']
                last=read(root/'workloads/checkpoints'/(key+'.json'))['final_plan']
                assert set(p.extents)<=set(map(tuple,last['extents']))
    m=tab('overall_performance')
    assert (m.groupby(['length','G']).method.nunique()==12).all() and len(m)==360
    assert (m.groupby(['length','G']).macs.nunique()==1).all()
    assert (m.groupby(['length','G']).controller_budget_B.nunique()==1).all()
    assert np.allclose(m.speedup*m.vs_P0,1)
    assert (m[m.method=='B4'].local_merges==0).all()
    assert tab('fixed_capacity_scaling').hw_storage_B.nunique()==1
    res=tab('area_breakdown').set_index('hw_id')
    leg=tab('hardware_resource_ledger')
    assert (leg.groupby('hw_id').storage_B.sum().sort_index()==res.hw_storage_B.sort_index()).all()
    assert pd.read_csv(d/'att_dram_resource_ledger.csv').storage_B.sum()==474016
    assert (tab('selected_capacity_fallback').allocated<=tab('selected_capacity_fallback').capacity).all()
    assert tab('selected_replay').matched_plan.all() and len(tab('selected_replay'))==30
    nums=pd.concat([tab('functional_regression'),tab('selected_numeric')])
    assert nums.passed.all() and not nums.failed_elements.sum() and tab('calibration').passed.all()
    for k in ('idram_replay','window_equivalence'):assert pd.read_csv(d/f'calibration/{k}.csv').passed.all()
    dev=InitializeAttDRAM(AttDRAMWorkload(32,4,128),d)
    dev.AllocateKVCache()
    assert dev.ExecuteAttention()['cycles']==27202
    dev.ReleaseContext()
    doc=(d/'ATT-EXP-06_report.md').read_text()
    assert len(re.findall(r'^## [0-9]+[.] ',doc,re.M))==30
    for k in re.findall(r'\]\(([^)]+)\)',doc):assert (d/k).is_file(),k
    figs=list((d/'figures').glob('*.png'))
    assert {int(p.name[3:5]) for p in figs}==set(range(1,26))-{22}
    for p in figs:
        with Image.open(p) as im:im.verify()
        ElementTree.parse(p.with_suffix('.svg'))
        assert p.with_suffix('.csv').exists() and p.name in doc
    return dict(required_csv=len(REQUIRED),csv_rows=counts,static=len(a),lifecycle_cases=len(c),
             steps=len(b),timing_jobs=unique,main=len(m),numerical=len(nums),elements=int(nums.elements.sum()),
             calibration=len(tab('calibration')),figures=len(figs),passed=True)

def audit(d):
    from att_dram.experiments.run_att_exp_06 import inventory,files
    manifest=read(d/'manifest.json')
    status=read(d/'freeze_status.json')
    frozen=read(d/'att_dram_frozen_manifest.json')
    before,src=inventory()
    assert digest(before)==manifest['frozen']['before']==manifest['frozen']['after']
    assert src==manifest['source_sha256']==frozen['source_sha256']
    assert digest(src)==status['source_sha256']
    result=files(d)
    result.pop('manifest.json')
    assert result==manifest['output_sha256']
    assert result.pop('freeze_status.json')==frozen['status_sha256']
    result.pop('att_dram_frozen_manifest.json')
    assert result==frozen['result_sha256'] and digest(result)==status['result_sha256']
    assert status['config_sha256']==result['final_att_dram.yaml']
    assert validate(d)==status['verified']==read(d/'validation_summary.json')
    print('PASS',len(before),'protected',len(src),'source',len(manifest['output_sha256']),'outputs',status['status'])
if __name__=='__main__':audit(Path(sys.argv[1]))
