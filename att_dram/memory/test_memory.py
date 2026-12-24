from dataclasses import replace
import unittest

from att_dram.microarchitecture.model import HW
from .layout import Layout
from .append import Buffer, dynamic, stream_test
from .joint import read_case
from .timing import DRAM


class MemoryChecks(unittest.TestCase):
    """Configured by the runner after IDRAM discovery."""
    @classmethod
    def setUpClass(cls):
        if not hasattr(cls,"spec"):
            from tempfile import TemporaryDirectory
            from pathlib import Path
            from .oracle import build, invoke
            from .settings import setup
            with TemporaryDirectory() as d:
                cls.spec = setup(invoke(build(Path(d))))

    def setUp(self):
        self.m = self.spec['memory']
        self.h = HW(**self.spec['pu'])

    def test_inverse_and_hierarchy(self):
        for mode in self.spec['matrix']['alignments']:
            for name in self.spec['matrix']['layouts']:
                a = Layout(name,130,32,8,200,32,dict(self.m,alignment=mode),kv=17)
                for t in (0,7,8,31,32,129,199):
                    for f in (0,15,129):
                        for v in (0,1):
                            addr = a.address(v,t,f)
                            self.assertEqual(a.inverse(addr),(v,t,f))
                            fields = a.decode(addr)
                            self.assertEqual(fields['bank'],t//a.block%a.banks)
                            self.assertEqual(fields['channel'],1)
                            self.assertEqual(fields['bg'],1)
                            self.assertEqual(fields['byte'],addr%a.burst)
                cap = a.capacity(200)
                self.assertEqual(cap['overhead'],cap['tile_or_reserve_padding']+cap['page_waste'])
        with self.assertRaises(OverflowError):
            Layout('B',128,32,16,131073,32,self.m)

    def test_refresh_and_queue(self):
        for policy in ('open','close'):
            m = dict(self.m,page=policy,queue=3)
            d = DRAM(m,[])
            d.submit([(0,i*m['burst'],i%4==0,None) for i in range(1024)],0,'fifo')
            self.assertGreater(d.stats['REFab'],0)
            self.assertLessEqual(d.peak,3)
            if policy=='close':
                self.assertEqual(d.stats['hit'],0)
            prev = 0
            for x in d.trace:
                if x['op'] in ('RD','WR'):
                    self.assertGreaterEqual(x['start_ps'],prev)
                    self.assertGreaterEqual((x['end_ps']-x['start_ps'])*m['link'],x['bytes']*m['pu_ps'])
                    prev=x['end_ps']

    def test_causal_flush_and_conflicts(self):
        for arb in ('row','fifo','reads','writes'):
            steps=[]
            d = dynamic(dict(self.m,arbitration=arb),self.h,'D',15,3,4,4,'full',save=steps)
            self.assertEqual([s['token'] for s in steps],[16,17,18])
            self.assertTrue(steps[0]['flush'])
            self.assertEqual(steps[-1]['bypass'],2*self.h.dim*2)
            self.assertEqual(d['total'],d['prefill']+sum(x['joint'] for x in steps)+d['final_drain'])
            self.assertGreater(d['turnarounds'],0)

    def test_writeback_interval(self):
        for name in 'BCD':
            steps = []
            row = dynamic(self.m,self.h,name,0,1,4,4,'partial',sub=16,save=steps)
            self.assertEqual(row['decode_wr_bytes'],self.h.dim*2)
            self.assertEqual(row['decode_wr_bytes'],steps[0]['write_bytes'])
            self.assertEqual(row['decode_rd_bytes'],steps[0]['read_bytes'])
            self.assertGreater(row['drain_wr_bytes'],0)
            self.assertEqual(row['write_bytes'],row['drain_wr_bytes']+steps[0]['write_bytes'])
            self.assertEqual(row['mixed_bw'],(steps[0]['write_bytes']+steps[0]['read_bytes'])/steps[0]['joint'])

    def test_real_spill_and_reload(self):
        congested = stream_test(self.m,self.h,8,1,'shared',1,16,4)
        enough = stream_test(self.m,self.h,8,8,'shared',1,16,4)
        self.assertGreater(congested['spills'],0)
        self.assertGreater(congested['reloads'],0)
        self.assertGreater(congested['write_bytes'],enough['write_bytes'])
        self.assertEqual(enough['spills'],0)
        self.assertEqual(enough['reload_bytes'],0)

    def test_boundary_ports_and_reads(self):
        for name in 'ABCDE':
            for n in (1,17,32,33):
                d = read_case(self.m,self.h,name,n,5,4)
                self.assertEqual(d['useful_bytes'],4*n*self.h.dim*2)
                self.assertEqual(d['transferred'],d['RD']*self.m['burst'])
                self.assertGreaterEqual(d['transferred'],d['useful_bytes'])
                self.assertLessEqual(d['utilization'],1)
                self.assertEqual(d['logical_bytes'],4*n*self.h.dim)
        with self.assertRaises(ValueError):
            read_case(dict(self.m,gather=16),self.h,'A',32,4,4)

    def test_shared_physical_bytes(self):
        a = Layout('D',128,32,16,17,32,self.m)
        d = DRAM(self.m)
        shadow = {}
        buf = Buffer(d,1,16,16,shadow=shadow)
        for i in range(17):
            buf.push((0,0),a,i,list(range(128)))
            self.assertEqual(len(shadow),(i+1)//16*2048)
        self.assertEqual(len(buf.active),1)
        buf.drain()
        self.assertEqual(len(shadow),17*128)
