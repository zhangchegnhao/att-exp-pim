"""Run from the project root with python -B -m att_dram.experiments.run_att_exp_00."""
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

import numpy as np
import torch
import yaml

from experiments.common import output_dir, write_csv, write_json
from att_dram.functional.config import DEFAULT, settings
from .audit import snapshot, sha, compare, digest
from .validate import run

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent


def version():
    proc = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    args = parser.parse_args()
    spec = settings(args.config)
    torch.set_num_threads(1)
    torch.manual_seed(spec['validation']['seeds'][0])
    torch.use_deterministic_algorithms(True)
    started = datetime.now(timezone.utc)
    stamp = started.strftime('%Y%m%dT%H%M%S%fZ')
    dest = output_dir('ATT-EXP-00', BASE / 'results' / 'ATT-EXP-00' / stamp)
    print(dest, flush=True)
    shutil.copyfile(args.config, dest / 'config_snapshot.yaml')
    before = snapshot(ROOT)
    sources = {str(p.relative_to(ROOT)): sha(p) for p in BASE.rglob('*')
               if p.is_file() and p.suffix in ('.py', '.md', '.yaml')
               and 'results' not in p.relative_to(BASE).parts}
    sources['experiments/common.py'] = sha(ROOT / 'experiments/common.py')
    suite = unittest.defaultTestLoader.discover(str(BASE / 'tests'), top_level_dir=str(ROOT))
    with (dest / 'unittest.txt').open('x') as log:
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    units = dict(run=result.testsRun, failed=len(result.errors)+len(result.failures))
    print('Unit tests', units, flush=True)
    tables = run(spec)
    for name, rows in tables.items():
        write_csv(dest / (name+'.csv'), rows)
        print(name, sum(r['passed'] for r in rows), '/', len(rows), flush=True)
    with tempfile.TemporaryDirectory() as temp:
        os.environ['MPLCONFIGDIR'] = temp
        import matplotlib
        from .figures import read_tables, plot, passed
        from .report import report
        env = dict(platform=platform.platform(), python=platform.python_version(),
                   torch=str(torch.__version__), numpy=np.__version__,
                   yaml=yaml.__version__, matplotlib=matplotlib.__version__)
        data = read_tables(dest)
        plot(data, dest)
        audit = compare(before, snapshot(ROOT))
        write_json(dest / 'frozen_audit.json', audit)
        ready = (audit['passed'] and result.wasSuccessful() and result.testsRun > 0 and
                 all(rows and passed(rows) == len(rows) for rows in data.values()))
        report(dest, data, spec, env, audit, units, ready)
    outputs = {str(f.relative_to(dest)): sha(f) for f in sorted(dest.rglob('*')) if f.is_file()}
    write_json(dest / 'manifest.json', dict(
        experiment='ATT-EXP-00', started_utc=started.isoformat(), finished_utc=datetime.now(timezone.utc).isoformat(),
        command=shlex.join(sys.orig_argv), cwd=str(Path.cwd()), git_head=version(),
        source_sha256=sources, source_tree_sha256=digest(sources),
        configuration=spec, config_file=str(args.config), seeds=spec['validation']['seeds'],
        sampled_seeds=sorted({r['seed'] for r in tables['functional_validation']}),
        environment=env, torch_threads=torch.get_num_threads(), output_dir=str(dest),
        output_sha256=outputs, tests=units, frozen=audit, passed=ready))
    print('PASS' if ready else 'FAIL', dest, flush=True)
    return 0 if ready else 1


if __name__ == '__main__':
    raise SystemExit(main())
