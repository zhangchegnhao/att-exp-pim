from pathlib import Path
import csv, json, yaml, ctypes as C
import numpy as np
R=Path("third_party/attacc_simulator/ramulator2").resolve()
V=Path("results/expert_v2/20261215T123407850745847Z")
def save(path,rows):
    rows=list(rows)
    with open(path,'w') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
def dump(p,data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False))
def bridge():
    lib=C.CDLL(str(Path("ramulator_bridge/libexpert.so").resolve()))
    lib.device.restype=C.c_void_p
    d=C.c_void_p(lib.device(bytes(R/'attacc_bank.yaml')))
    return lib,d
