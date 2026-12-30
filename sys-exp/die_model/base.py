import os,csv,json,yaml,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
s,o,p,u,j=[Path(os.environ[k]) for k in ['S','O','P','U','J']]
def csvin(f):
    with open(f) as h:return list(csv.DictReader(h))
def out(n,a):
    with (o/n).open('w') as h:
        w=csv.DictWriter(h,list(dict.fromkeys(k for r in a for k in r)));w.writeheader();w.writerows(a)
def save(n,x):
    (o/n).write_text(yaml.safe_dump(x,sort_keys=False,allow_unicode=True) if n.endswith('yaml') else json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def load(f):return yaml.safe_load(Path(f).read_text()) if str(f).endswith('yaml') else json.loads(Path(f).read_text())
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def doc(n,text):(o/n).write_text(text.strip()+'\n')
def matrix(n,keys,lines):out(n,[dict(zip(keys.split(),r.split('|'),strict=True)) for r in lines.strip().splitlines()])
def tab(keys,rows):return '\n'.join('|'+'|'.join(map(str,x))+'|' for x in [keys,['---']*len(keys),*rows])
prior=load(p/'unified_backend_config.yaml')
banks=csvin(p/'channel_die_mapping.csv')
atypes=['Normal','ATT','EXP']
model=load('configs/qwen3_30b_a3b.yaml')['model']
bundle=Path(load(u/'baseline.yaml')['attention']).parent
att=load(bundle/'final_att_dram.yaml')
raw=2**31
row=1024
page=16384
bank=2**24
sc=['conservative','reference','optimistic']
def timing(split=0,ii=0,setup=0,turn=0,stagger=0,bg_gap=0,grants=4,s0=16):
    return dict(split=split,ii=ii,setup=setup,turn=turn,stagger=stagger,bg_gap=bg_gap,grants=grants,s0=s0)

