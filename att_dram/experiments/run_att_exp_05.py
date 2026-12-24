"""ATT-EXP-05 reproducible measurement and publication. Never reuse an older result."""
import argparse,json,os,platform,shlex,shutil,subprocess,sys,tempfile
from pathlib import Path
from datetime import datetime,timezone
from experiments.common import output_dir,write_json
from att_dram.experiments.audit import snapshot,compare,sha,digest
from att_dram.memory.oracle import build,invoke,ROOT
from att_dram.memory.settings import BASE
from att_dram.mapping.checks import gates
from att_dram.mapping.api import settings,DEFAULT
from att_dram.mapping.campaign import Study

NAME='ATT-EXP-05'
HERE=BASE/'mapping'
OUTPUT=BASE/'results'/NAME


def inventory():
    frozen=snapshot(ROOT)
    source={}
    for p in BASE.rglob('*'):
        key=p.relative_to(BASE)
        if not p.is_file() or '__pycache__' in key.parts or key.parts[:2]==('results',NAME):continue
        bucket=source if HERE in p.parents or p in (DEFAULT,Path(__file__).resolve()) else frozen
        bucket[str(p.relative_to(ROOT))]=sha(p)
    return frozen,source


def files(d):
    return {str(p.relative_to(d)):sha(p) for p in sorted(d.rglob('*')) if p.is_file()}


def now():
    return datetime.now(timezone.utc)


def main():
    if not __debug__:raise RuntimeError('enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=DEFAULT)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--measure',action='store_true')
    mode.add_argument('--publish',type=Path)
    args=parser.parse_args()
    start=now()
    before,source=inventory()
    if args.publish:
        d=args.publish.resolve()
        assert d.parent==OUTPUT.resolve() and not (d/'manifest.json').exists()
        meta=json.loads((d/'measurement.json').read_text())
        assert meta['frozen_digest']==digest(before)
        assert all(source.get(k)==v for k,v in meta['sources'].items())
        assert all(sha(d/k)==v for k,v in meta['outputs'].items())
        s=json.loads((d/'resolved_config.json').read_text())
    else:
        d=output_dir(NAME,OUTPUT/start.strftime('%Y%m%dT%H%M%S%fZ'))
        for folder in ['raw','traces','figures','cost_tables','mapping_plans']:(d/folder).mkdir()
        s=settings(args.config)
        shutil.copyfile(args.config,d/'config_snapshot.yaml')
        write_json(d/'resolved_config.json',s)
    print(d,flush=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        os.environ['MPLCONFIGDIR']=temp
        if not args.publish:
            exe=build(tmp)
            assert all(s['memory'][k]==v for k,v in invoke(exe).items())
            supply=gates(s,exe,tmp,d)
            Study(s,d,supply).run(exe,tmp)
            meta=dict(started=start.isoformat(),measured=now().isoformat(),sources=source,outputs=files(d),
                      frozen_digest=digest(before),command=shlex.join(sys.orig_argv))
            write_json(d/'measurement.json',meta)
        if not args.measure:
            from att_dram.mapping.publish import publish
            publish(s,d)
    after,current=inventory()
    audit=compare(before,after)
    audit['scope']='Entire project excluding .git/.venv, attention bytecode, 05 sources and 05 results'
    audit['previous']={f'ATT-EXP-0{i}':sum(k.startswith(f'att_dram/results/ATT-EXP-0{i}/') for k in before) for i in range(5)}
    write_json(d/('measurement_audit.json' if args.measure else 'frozen_audit.json'),audit)
    assert audit['passed'] and all(current.get(k)==v for k,v in source.items())
    if not args.measure:
        import numpy,yaml,torch,pandas,matplotlib
        env={x.__name__:str(x.__version__) for x in (torch,numpy,yaml,pandas,matplotlib)}
        env.update(python=platform.python_version(),platform=platform.platform(),
                   compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
        assert all(sha(d/k)==v for k,v in meta['outputs'].items())
        counts={}
        for path in d.rglob('*.csv'):
            with path.open() as f:count=sum(1 for _ in f)-1
            assert count>0,path
            counts[str(path.relative_to(d))]=count
        write_json(d/'manifest.json',dict(experiment=NAME,passed=True,configuration=s,
            command=meta['command'],publish=shlex.join(sys.orig_argv),environment=env,cwd=str(ROOT),output_dir=str(d),
            started_utc=meta['started'],finished_utc=now().isoformat(),rows=counts,
            git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            frozen=audit,source_sha256=current,source_digest=digest(current),
            prior_manifests={p:sha(BASE/'results'/p/'manifest.json') for p in s['previous']},
            output_sha256=files(d)))
    print('PASS',d,flush=True)


if __name__=='__main__':main()
