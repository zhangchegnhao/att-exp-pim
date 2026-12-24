from dataclasses import replace
import unittest

import torch
from att_dram.functional.config import Config, settings
from att_dram.functional.kv_layout import KVCache
from att_dram.functional.reference import reference
from att_dram.functional.smu import State
from att_dram.functional.srnu import normalize
from .model import config, HW, Mode, STALLS
from .calibration import replay, trio
from .simulator import measure, Phase


class Constraints(unittest.TestCase):
    def setUp(self):
        self.h = HW(**config()['hardware'])
        torch.manual_seed(42)

    def test_waveform_limits(self):
        for m in trio(4):
            h = replace(self.h, bw=16, read_ii=2, mul_ii=2, tree_ii=3,
                        result_width=4, acc_banks=2, dots=1, feedback=5)
            for phase in ('qk','pv'):
                trace = []
                sim = Phase(h,m,5,[True]*31,phase,trace)
                result = sim.run()
                for names, ii in [(('fetch',),h.read_ii), (('mac',),max(h.mul_ii,h.tree_ii)),
                                   (('transfer',),1), (('rf_read',),1), (('acc',),1),
                                   (('ready',),1), (('score_write','partial_write','output_write'),1)]:
                    events = sorted((x['cycle'],x['duration']) for x in trace if x['event'] in names)
                    for (a,b),(t,_) in zip(events,events[1:]):
                        self.assertGreaterEqual(t, a+max(ii,b))
                self.assertEqual(result['cycles'],result['issues']+sum(result[k] for k in STALLS))
                for i,t in enumerate(sim.bus.sent):
                    if i>=h.outstanding:
                        self.assertGreaterEqual(t,sim.bus.done[i-h.outstanding])

    def test_raw_and_partial(self):
        h = replace(self.h, dots=1, feedback=4, bw=32)
        f,t,s = [measure(h,m,4,32) for m in trio(4)]
        self.assertGreater(f['raw'],0)
        self.assertEqual(t['raw'],0)
        self.assertGreater(s['raw'],0)
        p = measure(replace(h,partials=4), Mode('fixed',1),4,32)
        self.assertGreater(p['merge_service'],0)
        self.assertGreater(p['extra_adds'],0)
        self.assertLess(p['raw'],f['raw'])

    def test_ports_and_backpressure(self):
        m = Mode('spatial',4)
        h = replace(self.h, bw=32, feedback=1, result_width=4, retire_queue=1)
        busy = measure(h,m,4,32)
        self.assertGreater(busy['backpressure'],0)
        self.assertGreater(measure(replace(h,acc_banks=1),m,4,32)['buffer_write'],0)
        self.assertGreater(measure(replace(h,rf_width=8),m,4,32)['buffer_read'],0)
        self.assertGreater(busy['total_cycles'],measure(replace(h,ideal_ports=True),m,4,32)['total_cycles'])

    def test_mask_tail_numeric(self):
        h = replace(self.h,dim=67,partials=4)
        c = replace(Config(**settings()['hardware']),heads=5,kv_heads=1,weight='fp16',dim=h.dim)
        q = torch.randn(1,5,h.dim).half()
        k,v = [torch.randn(1,1,31,h.dim).half() for _ in range(2)]
        mask = (torch.arange(31)[None]%3 != 0)
        buf = next(KVCache(c,1).append(k,v,mask).blocks(0))[1]
        gold = reference(q,k,v,mask)
        for m in trio(4)+trio(8):
            for lanes in (8,16,32,64):
                y = replay(replace(h,lanes=lanes),m,5,buf,q[0],c)
                out = normalize(State(0,tuple(range(5)),*y))
                torch.testing.assert_close(out.double(),gold,**settings()['tolerances']['fp16'])

    def test_empty_and_limits(self):
        for mode in trio(4):
            self.assertEqual(Phase(self.h,mode,4,[False]*32,'pv').run()['issues'],0)
        for bad in (dict(lanes=3),dict(prefetch=0),dict(tile=17)):
            with self.assertRaises(ValueError):
                replace(self.h,**bad)
