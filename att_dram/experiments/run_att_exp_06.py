"""ATT-EXP-06. Hash-locked staging, content-addressed timing checkpoints and review bundle."""
import argparse,json,sys,tempfile,shutil,os,platform,subprocess,shlex
from datetime import datetime,timezone
from pathlib import Path
from experiments.common import write_csv,write_json
from att_dram.experiments.audit import snapshot,sha,digest,compare
from att_dram.integrated.model import CONFIG,BASE,config
from att_dram.integrated.validation import gates
from att_dram.integrated.campaign import Campaign
from att_dram.memory.oracle import build,ROOT

NAME='ATT-EXP-06'
OUT=BASE/'results'/NAME

def inventory():
    frozen=snapshot(ROOT)
    source={}
    for p in BASE.rglob('*'):
        key=p.relative_to(BASE)
        if not p.is_file() or '__pycache__' in key.parts or key.parts[:2]==('results',NAME):continue
        bucket=source if key.parts[0]=='integrated' or p in (CONFIG,Path(__file__).resolve()) else frozen
        bucket[str(p.relative_to(ROOT))]=sha(p)
    return frozen,source

def files(d):
    return {str(p.relative_to(d)):sha(p) for p in sorted(d.rglob('*')) if p.is_file()}

def previous(s,d):
    selected=set(s['previous']+[s['study']['inherit']])
    records=[]
    for path in sorted((BASE/'results').glob('ATT-EXP-0[0-5]/*/manifest.json')):
        x=json.loads(path.read_text())
        name=str(path.parent.relative_to(BASE/'results'))
        assert x['passed'] and all(sha(path.parent/k)==v for k,v in x['output_sha256'].items())
        diff=[k for k,v in x['source_sha256'].items() if sha(ROOT/k)!=v]
        assert name not in selected or not diff
        records.append(dict(batch=name,canonical=name in selected,manifest=sha(path),verified_outputs=len(x['output_sha256']),
            previous_audit=json.loads((path.parent/'frozen_audit.json').read_text())['passed'],source_differences=diff))
    assert len(selected)==sum(x['canonical'] for x in records)==6
    write_json(d/'calibration/history.json',records)

def now():return datetime.now(timezone.utc)

def main():
    if not __debug__:raise RuntimeError('assertions required')
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--measure',action='store_true')
    group.add_argument('--resume',type=Path)
    group.add_argument('--publish',type=Path)
    args=parser.parse_args()
    before,source=inventory()
    s=config()
    if args.resume or args.publish:
        d=(args.resume or args.publish).resolve()
        assert d.parent==OUT and not (d/'manifest.json').exists()
        meta=json.loads((d/'start.json').read_text())
        assert meta['frozen']==digest(before) and all(source.get(k)==v for k,v in meta['source'].items())
        assert s==json.loads((d/'resolved_config.json').read_text())
    else:
        d=OUT/now().strftime('%Y%m%dT%H%M%S%fZ')
        d.mkdir(parents=True)
        for folder in 'raw figures calibration hardware traces workloads'.split():(d/folder).mkdir()
        meta=dict(started=now().isoformat(),source=source,frozen=digest(before),command=shlex.join(sys.orig_argv))
        write_json(d/'start.json',meta)
        write_json(d/'resolved_config.json',s)
        shutil.copyfile(CONFIG,d/'config_snapshot.yaml')
    print(d,flush=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        os.environ['MPLCONFIGDIR']=temp
        if not args.publish:
            previous(s,d)
            gates(d,build(tmp),tmp)
            Campaign(d).run()
            measurement=dict(ended=now().isoformat(),files=files(d))
            write_json(d/'measurement.json',measurement)
        if not args.measure and not args.resume:
            measurement=json.loads((d/'measurement.json').read_text())
            assert all(sha(d/k)==v for k,v in measurement['files'].items())
            from att_dram.integrated.publish import publish
            publish(d,s)
    after,current=inventory()
    audit=compare(before,after)
    assert audit['passed'] and all(current.get(k)==v for k,v in source.items())
    expert={k:v for k,v in before.items() if not k.startswith('att_dram/')}
    audit.update(expert_files=len(expert),expert_sha256=digest(expert),exclusions=['.git','.venv','attention bytecode','06 code and results'])
    write_json(d/('measurement_audit.json' if args.measure or args.resume else 'frozen_audit.json'),audit)
    if not args.measure and not args.resume:
        import torch,numpy,pandas,matplotlib,yaml
        assert all(sha(d/k)==v for k,v in measurement['files'].items())
        from att_dram.integrated.publish import freeze
        freeze(d,current,files(d))
        env={k.__name__:str(k.__version__) for k in [torch,numpy,pandas,matplotlib,yaml]}
        env.update(python=platform.python_version(),platform=platform.platform(),
            compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
        write_json(d/'manifest.json',dict(experiment=NAME,passed=True,started_utc=meta['started'],finished_utc=now().isoformat(),
            cwd=str(ROOT),output_dir=str(d),command=meta['command'],publish=shlex.join(sys.orig_argv),environment=env,
            git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),frozen=audit,
            configuration=s,source_sha256=current,source_digest=digest(current),output_sha256=files(d)))
    print('PASS',d,flush=True)

if __name__=='__main__':main()
