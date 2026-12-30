import json,os,csv,hashlib,sys,yaml,math,shutil
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
I,Q,FINAL,SRCGPU,G,S,H,Z,TMP=[Path(os.environ[k]) for k in 'I Q FINAL SRCGPU G S H Z TMP'.split()]
def read(p):return json.loads(Path(p).read_text())
def rows(p):
 with open(p) as f:return list(csv.DictReader(f))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def save(n,v):
 (Q/n).write_text(yaml.safe_dump(v,sort_keys=False,allow_unicode=True) if n.endswith('yaml') else json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist())+'\n')
def write(n,seq):
 a=list(seq);assert a,n
 with (Q/n).open('w',newline='') as fp:
  w=csv.DictWriter(fp,list(dict.fromkeys(k for r in a for k in r)));w.writeheader();w.writerows(a)
def reject(fn,*args):
 try:fn(*args)
 except (ValueError,BufferError,KeyError):return True
 raise AssertionError(args)
def align(n,k):return -(-n//k)*k
def csvf(n):return rows(FINAL/(n+'.csv'))
def jf(n):return read(FINAL/(n+'.json'))
def j(n):return read(Q/(n+'.json'))
def conf(n):return yaml.safe_load((Q/n).read_text())
