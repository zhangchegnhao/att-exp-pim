from dataclasses import replace

import torch

from att_dram.functional.smu import State, empty, fold, merge, pairwise
from att_dram.functional.srnu import normalize
from att_dram.tests.common import TestBase


class SMU(TestBase):
    def test_identity_and_head_isolation(self):
        z = empty(1, 3, 0, (0, 1))
        a = State(0, z.heads, torch.tensor([[1., 0.]]), torch.ones_like(z.l), torch.randn_like(z.o))
        self.assertIs(fold([a], 2), a)
        for opt in (True, False):
            for x, y, target in [(z, z, z), (z, a, a), (a, z, a)]:
                s = merge(x, y, 2, opt)
                for key in ('m', 'l', 'o'):
                    self.assertTrue(torch.equal(getattr(s, key), getattr(target, key)))
                self.assertTrue(torch.isfinite(normalize(s)).all())
        for other in (replace(a, kv=1), replace(a, heads=(1, 0))):
            with self.assertRaises(ValueError):
                merge(a, other, 2)

    def test_merge_orders_and_extremes(self):
        for values in ([1e6, -1e6, 1e6], [-1e6, -1e6], [-1000., 0.], [2.],
                       [0., -1., 2., 7., -6.]):
            scores = torch.tensor(values)
            v = torch.randn(len(values), 2, self.c.dim)
            states = [State(0, (0, 1), s.expand(1, 2), torch.ones(1, 2), x[None])
                      for s, x in zip(scores, v)]
            truth = (scores.double().softmax(0)[:, None, None] * v.double()).sum(0)
            for opt in (True, False):
                for seq in (states, states[::-1]):
                    for reduce in (fold, pairwise):
                        result = reduce(seq, self.c.smu_lanes, opt)
                        self.close(normalize(result)[0], truth)
                        self.close(result.l, (scores.double() - scores.max()).exp().sum().expand(1, 2))
