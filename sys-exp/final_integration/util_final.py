import os,sys,hashlib,csv,json,itertools,shutil,math,yaml
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
F,R,W,D,G,O,H,J,C,S,Z=[Path(os.environ[k]) for k in "F R W D G O H J C S Z".split()]
sys.path.append(os.environ['ARROW_SITE'])
sys.path.append(str(D))
def read(p):return json.loads(Path(p).read_text())
def rows(p):
 with open(p) as f:return list(csv.DictReader(f))
def lines(p):
 with open(p) as f:
  for x in f:yield json.loads(x)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def save(n,x):
 (R/n).write_text(yaml.safe_dump(x,sort_keys=False,allow_unicode=True) if n.endswith('.yaml') else json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist())+'\n')
def write(n,rr):
 rr=list(rr)
 with (R/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader()
  for r in rr:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()})
def key(x):return int(x['layer_id']),int(x['expert_id'])
def link(a,b):
 p=R/b
 if p.exists():assert sha(p)==sha(R/a)
 else:os.link(R/a,p)
