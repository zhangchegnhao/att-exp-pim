"""Run frozen lifecycle API on the two representative per-context loads."""
import os,json
from pathlib import Path
from att_dram.integrated.final import InitializeAttDRAM,AttDRAMWorkload
from io_utils import A
from att_dram.integrated.execution import meta
o=Path(os.environ['O'])
logs=[]
for length in (512,2048):
    a=InitializeAttDRAM(AttDRAMWorkload(32,4,length),A,{'capacity':14876672},fast=True)
    z=a.AllocateKVCache();assert a.strategy=='Extended-M6'
    for step in range(1,16):
        last=set(a.plan.extents);a.AppendKV()
        assert last<=set(a.plan.extents) and a.phase=='visible'
        b=a.ExecuteAttention()
        assert b['vtb_bypass']>0 and b['step_WR']>0
        live=len(a.buf.active)
        delta=a.ReleaseContext(step==15)
        logs.append(dict(input_length=length,step=step,positions=a.w.length,extents=len(a.plan.extents),descriptor_B=meta(a.w,a.plan,a.h),VTB_before_release=live,
           VTB_bypass_B=b['vtb_bypass'],writes=b['step_WR'],drained=bool(delta),phase=a.phase))
        print(length,step,live,a.phase,flush=True)
    assert not a.buf.active and a.phase=='closed' and delta>0
    check=InitializeAttDRAM(AttDRAMWorkload(32,4,length+15),A,{"capacity":14876672},fast=True)
    assert set(check.AllocateKVCache().extents)==set(a.plan.extents)
(o/'att_api_lifecycle.json').write_text(json.dumps(logs,indent=2)+'\n')

