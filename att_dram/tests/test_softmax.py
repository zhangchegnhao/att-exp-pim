from dataclasses import replace

import torch

from att_dram.functional.softmax import bg_softmax
from att_dram.tests.common import TestBase


class Softmax(TestBase):
    def test_no_divide_and_rounding(self):
        scores = torch.tensor([[[[0., -1., 1e5], [-1., -1., 1e5]]]])
        valid = torch.tensor([[[True, True, False]]])
        m, l, w = bg_softmax(scores, valid, replace(self.c, weight='fp16'))
        self.assertEqual(m.tolist(), [[[0., -1.]]])
        self.assertTrue(torch.equal(l, w.float().sum(-1)))
        self.assertEqual(w.dtype, torch.half)
        self.assertEqual(w[0, 0, 1].tolist(), [1., 1., 0.])
        _, exact, _ = bg_softmax(scores, valid, replace(self.c, weight='fp16', round_sum=False))
        self.assertFalse(torch.equal(exact, l))
        self.assertTrue(torch.equal(bg_softmax(scores, valid, self.c)[1], exact))

    def test_empty_and_underflow(self):
        scores = torch.tensor([[[[1e5, -1e5]], [[0., 0.]]]])
        m, l, w = bg_softmax(scores, torch.tensor([[[True, True], [False, False]]]), self.c)
        self.assertEqual(w.flatten().tolist(), [1, 0, 0, 0])
        self.assertEqual(l.flatten().tolist(), [1, 0])
        self.assertTrue(torch.isneginf(m[0, 1]).all())
