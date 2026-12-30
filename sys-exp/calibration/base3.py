import os,json,yaml,csv,hashlib,math,itertools,shutil,re,sys
from pathlib import Path
from collections import Counter,defaultdict
s,p,z,u,o,j,c,h,b0,v=[Path(os.environ[x]).resolve() for x in 'S P Z U O J C H B0 V3'.split()]
def read(f):
    f=Path(f)
    return yaml.safe_load(f.read_text()) if f.suffix=='.yaml' else json.loads(f.read_text())
def get(n):return read(h/n)
def rows(f):
    with open(f) as stream:return list(csv.DictReader(stream))
def small(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def save(n,x):
    (h/n).write_text(yaml.safe_dump(x,sort_keys=False,allow_unicode=True) if n.endswith('yaml') else json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def doc(n,x):(h/n).write_text(x.strip()+'\n')
def out(n,data,keys=None):
    with (h/n).open('w',newline='') as f:
        w=csv.DictWriter(f,keys or list(dict.fromkeys(k for r in data for k in r)))
        w.writeheader()
        for r in data:w.writerow({k:small(v) if type(v) in (tuple,dict,list) else v for k,v in r.items()})
def table(n,header,x):out(n,[dict(zip(header.split(),line.split('|'),strict=True)) for line in x.strip().splitlines()])
def sha(f):
    val=hashlib.sha256()
    with open(f,'rb') as stream:
        for a in iter(lambda:stream.read(2**20),b''):val.update(a)
    return val.hexdigest()
def reject(fn,*args):
    try:fn(*args)
    except (ValueError,KeyError,RuntimeError):return True
    raise AssertionError(args)
conf=read(o/'static_placement_hardware_config.yaml')
ref=read(z/'hbm3_reference_die.yaml')
cases=read(o/'kv_capacity_validation.json')['cases']
bank=1<<24;page=16384
def align(n,g=page):return (n+g-1)//g*g
