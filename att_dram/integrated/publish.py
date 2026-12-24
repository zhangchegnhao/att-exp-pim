"""Publish a review candidate after all structural and numerical checks."""
from .tables import save,read,tables,pd,config,BASE,yaml,write_json
from .supplement import measure
from .extras import extra
from .selection import candidate,decisions
from .plots import draw
from att_dram.experiments.audit import sha,digest

def publish(d,s):
    print('matched layer and control experiments',flush=True)
    measure(d)
    extra(d)
    print('counters and profiles',flush=True)
    f,m,dyn=tables(d)
    candidate(d,s,f,m,dyn)
    decisions(d)
    print('figures',flush=True)
    draw(s,d)
    from .report import write
    write(d)
    from .audit import validate
    write_json(d/'validation_summary.json',validate(d))

def freeze(d,current,outputs):
    config_hash=outputs['final_att_dram.yaml']
    final=yaml.safe_load((d/'final_att_dram.yaml').read_text())
    status=dict(status='ready_for_review',approved=False,physical_freeze=False,
        levels={'1_functional':'ready_for_review','2_simulation':'ready_for_review',
                '3_cost':'D parameterized proxy only, no physical calibration','4_hardware':'blocked'},
        frozen_modules=['functional FP16/FP32 path','PU / ACG / DRAM / R0 event simulator','Extended-M6 deployment'],
        frozen_parameters={k:final[k] for k in ['hardware','pu','bank_acg','memory','precision','policy','capacity']},
        verified=read(d/'validation_summary.json'),outstanding=['W2/W3 trace','full inference','physical DRAM density',
        'target process, RTL, timing, macros and routing','calibrated power and thermal','cross-PCH state reduction',
        'die topology','joint expert cost normalization','user sign-off'],
        evidence='simulated cycles, W0/W1 and symbolic D resource estimates',
        scope='one attention layer per logical PCH, A resident, B lockstep, separate C parameter study',
        source_sha256=digest(current),config_sha256=config_hash,result_sha256=digest(outputs),
        digest_scope='all payload files before freeze_status, frozen_manifest and manifest',
        allowed_changes=['new batch for new validation or parameters','new external adapters consuming the frozen interface',
                         'no in-place changes to historical inputs or results'])
    write_json(d/'freeze_status.json',status)
    write_json(d/'att_dram_frozen_manifest.json',dict(experiment='ATT-EXP-06',status=status['status'],
        source_sha256=current,config_sha256=config_hash,result_sha256=outputs,status_sha256=sha(d/'freeze_status.json'),
        history=read(d/'calibration/history.json'),audit=read(d/'frozen_audit.json')))
