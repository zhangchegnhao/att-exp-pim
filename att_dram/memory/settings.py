from dataclasses import replace
from pathlib import Path
import yaml
from att_dram.microarchitecture.model import HW
from .oracle import HERE

BASE = HERE.parent
DEFAULT = BASE/'configs/kv_layout_validation.yaml'


def setup(timing,path=DEFAULT):
    spec = yaml.safe_load(Path(path).read_text())
    old = BASE/'results'/spec['previous'][1]/'config_snapshot.yaml'
    h = HW(**yaml.safe_load(old.read_text())['hardware'])
    m = dict(spec['memory'],**timing,pu_ps=1000000//h.frequency_mhz,outstanding=h.outstanding)
    channels,pchs,ranks,groups,banks,rows,cols,prefetch,dq = timing['org']
    m['bank_size'] = rows*cols*prefetch*dq//8
    assert m['row']==cols*prefetch*dq//8 and m['burst']==prefetch*dq//8
    assert 0<m['banks']<=banks and 0<m['queue'] and 0<m['link']
    spec['memory'] = m
    spec['pu'] = vars(h)
    return spec
