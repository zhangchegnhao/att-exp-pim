"""Reproducible ATT-EXP-01 campaign. Run as a module from the repository root."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch
import yaml
from experiments.common import output_dir, write_csv, write_json
from att_dram.experiments.audit import compare, digest, sha, snapshot
from att_dram.microarchitecture.model import BASE, DEFAULT, HW, config
from att_dram.microarchitecture.calibration import calibrate, regress
from att_dram.microarchitecture.campaign import campaign

ROOT = BASE.parent


def frozen():
    files = snapshot(ROOT)
    for p in BASE.rglob('*'):
        relative = p.relative_to(BASE)
        if (relative.parts[0]=='microarchitecture' or relative.parts[:2]==('results','ATT-EXP-01')
                or p in (DEFAULT, Path(__file__).resolve()) or '__pycache__' in relative.parts):
            continue
        if p.is_file():
            files[str(p.relative_to(ROOT))] = sha(p)
    return files


def sources():
    paths = [Path(__file__).resolve(),DEFAULT]+[x for x in (BASE/'microarchitecture').rglob('*')
            if x.is_file() and '__pycache__' not in x.parts]
    return {str(x.relative_to(ROOT)):sha(x) for x in paths}


def run(spec, h, dest):
    raw = dest/'raw'
    for d in [raw,dest/'figures',dest/'traces']:
        d.mkdir()
    suite = unittest.defaultTestLoader.loadTestsFromName('att_dram.microarchitecture.test_simulator')
    with (dest/'unittest.txt').open('x') as f:
        result = unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
    if not result.wasSuccessful() or not result.testsRun:
        raise RuntimeError('resource tests failed')
    checks = list(calibrate(h,spec))
    write_csv(raw/'calibration.csv',checks)
    numeric = list(regress(spec,h))
    assert len(numeric)==5
    write_csv(raw/'functional_regression.csv',numeric)
    print('Passed unit tests, calibration and numerical replay',flush=True)
    counts = campaign(dest,h,spec)
    counts.update(calibration=len(checks),functional_regression=len(numeric))
    return result.testsRun,counts


def main():
    if not __debug__:
        raise RuntimeError('do not disable resource assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=DEFAULT)
    args = parser.parse_args()
    spec = config(args.config)
    h = HW(**spec['hardware'])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = datetime.now(timezone.utc)
    dest = output_dir('ATT-EXP-01',BASE/'results'/'ATT-EXP-01'/started.strftime('%Y%m%dT%H%M%S%fZ'))
    print(dest,flush=True)
    shutil.copyfile(args.config,dest/'config_snapshot.yaml')
    before = frozen()
    source = sources()
    try:
        units, counts = run(spec,h,dest)
        with tempfile.TemporaryDirectory() as temp:
            os.environ['MPLCONFIGDIR'] = temp
            import matplotlib
            import numpy as np
            import pandas as pd
            from att_dram.microarchitecture.plots import plot
            from att_dram.microarchitecture.report import report
            from att_dram.microarchitecture.verify import verify
            plot(dest,spec)
            verify(dest,spec,counts)
            report(dest,spec,counts,units)
    finally:
        after = frozen()
        audit = compare(before,after)
        audit['att00_files'] = sum(k.startswith('att_dram/') for k in before)
        audit['att00_result_files'] = sum(k.startswith('att_dram/results/ATT-EXP-00/') for k in before)
        audit['excluded'] = ['.git','.venv','ATT-EXP-01 source and results','att_dram bytecode']
        write_json(dest/'frozen_audit.json',audit)
    assert audit['passed'] and source == sources()
    git = subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True)
    outputs = {str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    write_json(dest/'manifest.json',dict(experiment='ATT-EXP-01',started_utc=started.isoformat(),
        finished_utc=datetime.now(timezone.utc).isoformat(),command=shlex.join(sys.orig_argv),
        cwd=str(Path.cwd()),git_head=git.stdout.strip(),source_sha256=source,source_digest=digest(source),
        config=spec,previous_manifest=sha(BASE/'results'/spec['previous']/'manifest.json'),
        seed=int(pd.read_csv(dest/'raw/functional_regression.csv').seed.iloc[0]),unit_tests=units,
        platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        torch=str(torch.__version__),matplotlib=matplotlib.__version__,yaml=yaml.__version__,
        torch_threads=torch.get_num_threads(),output_dir=str(dest),output_sha256=outputs,
        rows=counts,frozen=audit,passed=True))
    print('PASS',dest,flush=True)


if __name__ == '__main__':
    main()
