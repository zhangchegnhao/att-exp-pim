from xml.etree import ElementTree
from PIL import Image
import pandas as pd

from .model import STALLS


def verify(dest,spec,counts):
    v = spec['matrix']
    for key, count in counts.items():
        df = pd.read_csv(dest/'raw'/(key+'.csv'))
        assert len(df) == count > 0
        if 'total_cycles' in df:
            assert (df.total_cycles >= df.lower_bound).all()
            assert (df.total_cycles == df.qk_cycles+df.pv_cycles).all()
        if 'issues' in df:
            assert (df.total_cycles == df.issues+df[list(STALLS)].sum(axis=1)).all()
        if 'total_cycles' in df and 'issued_lane_util' in df and 'issues' in df:
            assert (df.utilization.between(0,1) & df.issued_lane_util.between(0,1)).all()
            assert (df.partial_reads == df.partial_writes).all()
            if 'word' in df:
                assert (df.kv_words*df.word == df.transferred_kv_bytes).all()
                assert (df.macs==2*df.g*df.length*df['dim']).all()
        if key=='architecture_selection':
            assert count==len(v['ratios'])*len(v['feedbacks'])*len(v['bandwidths'])
        if key=='sequence_length_sensitivity':
            assert set(df.query('variant=="length"').length)==set(v['lengths'])
        if key=='layer_aggregate':
            assert (df.heads==df.g*df.kv_heads).all()
            assert (df.query("attention=='MQA'").kv_heads==1).all()
            assert (df.query("attention=='GQA'").kv_heads>1).all()
            assert df.groupby('heads').sum_macs.nunique().max()==1
    for i in range(1,13):
        plots = list((dest/'figures').glob(f'fig{i:02}_*.png'))
        assert len(plots)==(3 if i==11 else 1)
        for p in plots:
            Image.open(p).verify()
            assert ElementTree.parse(p.with_suffix('.svg')).getroot().tag.endswith('svg')
            assert not pd.read_csv(p.with_suffix('.csv')).empty
