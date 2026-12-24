"""Bank-local KV layout evaluation. Independent of the frozen experiment drivers."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import yaml
from experiments.common import output_dir,write_json
from att_dram.experiments.audit import compare,digest,sha,snapshot
from att_dram.memory.oracle import HERE,ROOT,RAM,build,invoke
from att_dram.memory.settings import BASE,DEFAULT,setup
from att_dram.memory.test_memory import MemoryChecks
from att_dram.memory.checks import gates
from att_dram.memory.campaign import collect


def inventory():
    frozen = snapshot(ROOT)
    source = {}
    for path in BASE.rglob('*'):
        key = path.relative_to(BASE)
        if (not path.is_file() or '__pycache__' in key.parts or
                key.parts[:2]==('results','ATT-EXP-02')):
            continue
        target = source if HERE in path.parents or path in (DEFAULT,Path(__file__).resolve()) else frozen
        target[str(path.relative_to(ROOT))] = sha(path)
    return frozen,source


def main():
    if not __debug__:
        raise RuntimeError('resource assertions must stay enabled')
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=DEFAULT)
    args=parser.parse_args()
    started=datetime.now(timezone.utc)
    dest=output_dir('ATT-EXP-02',BASE/'results'/'ATT-EXP-02'/started.strftime('%Y%m%dT%H%M%S%fZ'))
    print(dest,flush=True)
    for name in ('raw','figures','traces'):
        (dest/name).mkdir()
    shutil.copyfile(args.config,dest/'config_snapshot.yaml')
    before,source=inventory()
    try:
        with tempfile.TemporaryDirectory() as directory:
            tmp=Path(directory)
            os.environ['MPLCONFIGDIR']=directory
            exe=build(tmp)
            spec=setup(invoke(exe),args.config)
            write_json(dest/'resolved_config.json',spec)
            MemoryChecks.spec=spec
            suite=unittest.defaultTestLoader.loadTestsFromTestCase(MemoryChecks)
            with (dest/'unittest.txt').open('x') as f:
                result=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
            assert result.wasSuccessful() and result.testsRun>0
            gates(spec,exe,tmp,dest)
            collect(spec,dest)
            from att_dram.memory.plots import plot
            from att_dram.memory.verify import verify
            from att_dram.memory.report import report
            plot(dest,spec)
            counts=verify(dest,spec)
            report(dest,spec,counts)
    finally:
        after,new_source=inventory()
        audit=compare(before,after)
        audit['previous']={p:sum(k.startswith('att_dram/results/'+p+'/') for k in before)
                           for p in ('ATT-EXP-00','ATT-EXP-01')}
        audit['scope']='Regular files outside .git, .venv, att_dram bytecode and ATT-EXP-02'
        write_json(dest/'frozen_audit.json',audit)
    assert audit['passed'] and all(new_source[k]==x for k,x in source.items())
    source=new_source
    import torch,numpy,pandas,matplotlib
    env={lib.__name__:str(lib.__version__) for lib in (torch,numpy,pandas,matplotlib,yaml)}
    env.update(platform=platform.platform(),python=platform.python_version(),
               compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
    outputs={str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    write_json(dest/'manifest.json',dict(experiment='ATT-EXP-02',started_utc=started.isoformat(),
        finished_utc=datetime.now(timezone.utc).isoformat(),cwd=str(Path.cwd()),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256=source,source_digest=digest(source),environment=env,
        device_files={str(p.relative_to(ROOT)):sha(p) for p in (
            RAM/'attacc_bank.yaml',RAM/'libramulator.so',RAM/'src/dram/impl/HBM3-PIM.cpp')},
        prior_manifests={p:sha(BASE/'results'/p/'manifest.json') for p in spec['previous']},
        command=shlex.join(sys.orig_argv),seed=spec['matrix']['seed'],configuration=spec,
        output_dir=str(dest),output_sha256=outputs,rows=counts,tests=result.testsRun,
        frozen=audit,passed=True))
    print('PASS',dest,flush=True)


if __name__=='__main__':
    main()
