"""Run only ATT-EXP-04. Old models, device and experiments are read-only inputs."""
import argparse,json,os,platform,shlex,shutil,subprocess,sys,tempfile
from datetime import datetime,timezone
from pathlib import Path
import yaml
from experiments.common import output_dir,write_json
from att_dram.experiments.audit import snapshot,compare,sha,digest
from att_dram.memory.oracle import build,invoke,ROOT
from att_dram.memory.settings import BASE
from att_dram.reduction.checks import gates
from att_dram.reduction.campaign import collect

DEFAULT=BASE/'configs/reduction_validation.yaml'
HERE=BASE/'reduction'
NAME='ATT-EXP-04'


def inventory():
    frozen=snapshot(ROOT)
    source={}
    for p in BASE.rglob('*'):
        key=p.relative_to(BASE)
        if not p.is_file() or '__pycache__' in key.parts or key.parts[:2]==('results',NAME):
            continue
        bucket=source if HERE in p.parents or p in (DEFAULT,Path(__file__).resolve()) else frozen
        bucket[str(p.relative_to(ROOT))]=sha(p)
    return frozen,source


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=DEFAULT)
    args=parser.parse_args()
    start=datetime.now(timezone.utc)
    dest=output_dir(NAME,BASE/'results'/NAME/start.strftime('%Y%m%dT%H%M%S%fZ'))
    print(dest,flush=True)
    for k in ('raw','traces','figures'):
        (dest/k).mkdir()
    shutil.copyfile(args.config,dest/'config_snapshot.yaml')
    before,source=inventory()
    try:
        s=yaml.safe_load(args.config.read_text())
        old=json.loads((BASE/'results'/s['previous'][3]/'resolved_config.json').read_text())
        s.update(memory=old['memory'],pu=old['pu'],pipeline=old['default'])
        write_json(dest/'resolved_config.json',s)
        with tempfile.TemporaryDirectory() as td:
            os.environ['MPLCONFIGDIR']=td
            exe=build(Path(td))
            assert all(s['memory'][k]==v for k,v in invoke(exe).items())
            gates(s,exe,Path(td),dest)
            rows,axes=collect(s,dest)
            from att_dram.reduction.publish import publish
            counts=publish(s,dest,rows,axes)
    finally:
        after,current=inventory()
        audit=compare(before,after)
        audit['scope']='project excluding .git, .venv, att_dram bytecode and phase 04 code and results'
        audit['previous']={f'ATT-EXP-0{i}':sum(k.startswith(f'att_dram/results/ATT-EXP-0{i}/') for k in before) for i in range(4)}
        write_json(dest/'frozen_audit.json',audit)
    assert audit['passed'] and current==source
    import torch,numpy,pandas,matplotlib
    env={x.__name__:str(x.__version__) for x in (torch,numpy,yaml,pandas,matplotlib)}
    env.update(python=platform.python_version(),platform=platform.platform(),
               compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
    write_json(dest/'manifest.json',dict(experiment=NAME,passed=True,configuration=s,
        command=shlex.join(sys.orig_argv),environment=env,cwd=str(ROOT),output_dir=str(dest),
        started_utc=start.isoformat(),finished_utc=datetime.now(timezone.utc).isoformat(),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        frozen=audit,source_sha256=current,source_digest=digest(current),rows=counts,
        prior_manifests={p:sha(BASE/'results'/p/'manifest.json') for p in s['previous']},
        output_sha256={str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}))
    print('PASS',dest,flush=True)


if __name__=='__main__':
    main()
