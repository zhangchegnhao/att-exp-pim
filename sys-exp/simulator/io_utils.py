import csv, json, hashlib, os
from pathlib import Path
import yaml

S = Path('../sys-exp')
O = Path(os.environ['SYS00_OUT'])
A = Path('att_dram/results/ATT-EXP-06/20261224T102857833884Z')
E = Path('results/expert_v4_phase_b/20261215T144924626842343Z')
P = Path('results/expert_v4_phase_a/20261215T140352203329548Z')
M = Path('configs/qwen3_30b_a3b.yaml')
R = Path.home()/'gpu_hbm_cxl/traces/real/qwen3_30b_a3b'

def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):
            h.update(chunk)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def config(path):
    return yaml.safe_load(Path(path).read_text())

def write(name, obj):
    (O/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())+'\n')

def table(name, rows, keys=None):
    with (O/name).open('w',newline='') as f:
        out = csv.DictWriter(f,fieldnames=keys or list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))

def lines(name, records):
    with (O/name).open('w') as f:
        for r in records:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
