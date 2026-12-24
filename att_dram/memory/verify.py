from xml.etree import ElementTree
from PIL import Image
import pandas as pd
from att_dram.microarchitecture.model import STALLS


def verify(root,spec):
    counts={}
    v,m=spec['matrix'],spec['memory']
    def table(name):
        return pd.read_csv(root/'raw'/(name+'.csv'))
    steps=table('decode_steps').groupby('run')
    totals=steps[['read','append','joint','read_bytes','write_bytes']].sum()
    for path in sorted((root/'raw').glob('*.csv')):
        df=table(path.stem)
        counts[path.stem]=len(df)
        assert len(df),path.name
        if 'passed' in df:
            assert df.passed.all()
        if 'ACT' in df and 'miss' in df:
            assert (df.RD+df.WR==df.miss+df.hit+df.conflict).all()
            assert (df.peak_queue<=min(m['queue'],m['outstanding'])).all()
            assert (df.read_bytes==df.RD*df.get('burst',m['burst'])).all()
            assert (df.write_bytes==df.WR*df.get('burst',m['burst'])).all()
        if 'logical_words' in df:
            assert (df.cycles==df.qk_cycles+df.pv_cycles).all()
            assert (df.cycles==df.issues+df[list(STALLS)].sum(axis=1)+df.write_fence).all()
            assert (df.utilization.between(0,1)&df.pv_lane_util.between(0,1)).all()
            assert (df.transferred==df.physical_reads*df.burst).all()
            assert (df.transferred>=df.useful_bytes).all()
        if 'final_drain' in df:
            assert (df.total==df.prefill+df.decode_cycles+df.final_drain).all()
            assert (df.decode_cycles==df.read_cycles+df.append_cycles).all()
            assert (df.write_bytes-df.masked_bytes==df.useful_all_writes).all()
            assert (df.write_bytes==df.prefill_wr+df.decode_wr_bytes+df.drain_wr_bytes).all()
            assert (abs(df.mixed_bw*df.decode_cycles-df.decode_wr_bytes-df.decode_rd_bytes)<1e-6).all()
            if 'run' in df:
                z=totals.loc[df.run]
                for aggregate,per_step in [('read_cycles','read'),('append_cycles','append'),
                        ('decode_cycles','joint'),('decode_rd_bytes','read_bytes'),('decode_wr_bytes','write_bytes')]:
                    assert (df[aggregate].to_numpy()==z[per_step].to_numpy()).all()
                if 'budget' in df:
                    assert (df.extra_buffer<=df.budget).all()
        if 'allocated_bytes' in df:
            assert (df.logical_bytes+df.overhead==df.allocated_bytes).all()
            assert (df.storage_efficiency.between(0,1)).all()
    assert len(table('mac_tile_codesign'))==2*len(v['lanes'])*len(v['tiles'])*len(v['blocks'])
    seq=table('sequence_length_sensitivity')
    assert set(seq.length)==set(v['lengths']) and seq.groupby('length').layout.nunique().min()==5
    assert (seq[seq.length==max(v['lengths'])].REFab>0).all()
    aggregate=table('aggregate_work')
    assert aggregate.macs.nunique()==1
    assert (aggregate.query("attention=='MQA'").kv_heads==1).all()
    assert (aggregate.query("attention=='GQA'").kv_heads>1).all()
    for i in range(1,17):
        figures=list((root/'figures').glob(f'fig{i:02}_*.png'))
        assert len(figures)==(3 if i==6 else 1)
        for png in figures:
            Image.open(png).verify()
            assert ElementTree.parse(png.with_suffix('.svg')).getroot().tag.endswith('svg')
            assert not pd.read_csv(png.with_suffix('.csv')).empty
    return counts
