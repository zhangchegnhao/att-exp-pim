from dataclasses import replace

import torch

from att_dram.functional.mapping import contexts
from att_dram.functional.pu import Counts, make_pu, tree
from att_dram.tests.common import MODES, TestBase


class PU(TestBase):
    def test_qk_pv_and_counts(self):
        for pu, segments in MODES:
            for tile in (8, 16, 32):
                c = replace(self.c, pu=pu, segments=segments, tile=tile)
                q, k, v, mask = self.inputs(c, c.block)
                k, v = k[:, :1], v[:, :1]
                mask[:, tile//2:tile] = False
                mask[0] = False
                counts = Counts()
                engine = make_pu(c, counts)
                for hs in contexts(c, 0):
                    query = q[:, hs]
                    scores = engine.qk(query, k, mask[:, None])
                    truth = query.double() @ k[:, 0].double().transpose(1, 2)
                    self.close(scores[:, 0], truth.masked_fill(~mask[:, None], 0))
                    weights = torch.randn_like(scores)
                    packed = v.unflatten(2, (-1, tile)).transpose(-1, -2).contiguous()
                    out = engine.pv(weights, packed, mask[:, None])
                    expected = weights[:, 0].double().masked_fill(~mask[:, None], 0) @ v[:, 0].double()
                    self.close(out[:, 0], expected)
                visits = {'fixed': 5, 'temporal': 2, 'spatial': (5+segments-1)//segments}[pu]
                n = int(mask.sum())
                reads = sum(int(row[i:i+min(tile, 16)].any()) for row in mask
                            for i in range(0, c.block, min(tile, 16)))
                self.assertEqual(counts.k_words, 2*n*visits)
                self.assertEqual(counts.v_words, reads*c.dim*visits)
                self.assertEqual(counts.totals()['macs'], 2*5*c.dim*n)
                self.assertEqual(counts.totals()['kv_bytes'], 4*n*c.dim*visits)

    def test_pairing_and_segment_isolation(self):
        x = torch.tensor([[1e8, 1, -1e8, 1], [1, 2, 3, 4]])
        self.assertEqual(tree(x).tolist(), [0, 10])
        c = replace(self.c, pu='spatial', segments=4, dim=16)
        q = torch.eye(16, dtype=torch.half)[[0, 5, 15]][None]
        k = torch.arange(16, dtype=torch.half).reshape(1, 1, 1, 16)
        out = make_pu(c, Counts()).qk(q, k, torch.ones(1, 1, 1, dtype=torch.bool))
        self.assertEqual(out.flatten().tolist(), [0, 5, 15])

    def test_reject_bad_settings(self):
        for args in (dict(heads=9), dict(tile=64), dict(tile=7), dict(pu='spatial', segments=3),
                     dict(segments=2), dict(lanes=12), dict(weight='bf16'), dict(banks=0)):
            with self.assertRaises(ValueError):
                replace(self.c, **args)
