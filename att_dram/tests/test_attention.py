from dataclasses import replace

import torch

from att_dram.functional.attention import attention
from att_dram.functional.kv_layout import KVCache
from att_dram.functional.reference import reference
from att_dram.tests.common import MODES, TestBase


class Decode(TestBase):
    def test_reference_head_mapping(self):
        q, k, v, mask = self.inputs(self.c, 7)
        mask[0] = False
        mask[1] = False
        mask[1, 3] = True
        for dtype in (torch.float32, torch.float64):
            y = reference(q, k, v, mask, dtype)
            self.assertEqual(y.dtype, dtype)
            self.assertFalse(y[0].any())
            for h in range(self.c.heads):
                self.assertTrue(torch.equal(y[1, h], v[1, h // 5, 3]))

    def test_all_modes_and_uneven_groups(self):
        for kv in (10, 2, 1):
            c = replace(self.c, kv_heads=kv, banks=3, bgs=2, token_pchs=2)
            q, k, v, mask = self.inputs(c, 417)
            mask[0] = False
            mask[1, :c.block] = False
            expected = reference(q, k, v, mask)
            for mode, segments in MODES:
                for weight in ('fp32', 'fp16'):
                    cfg = replace(c, pu=mode, segments=segments, weight=weight)
                    cache = KVCache(cfg, 2).append(k, v, mask)
                    out, counts, cuts = attention(q, cache, True)
                    for y in [out, *cuts.values()]:
                        self.close(y, expected, weight)
                    self.assertEqual(counts.qk_macs, int(mask.sum()) * c.heads * c.dim)

    def test_append_latest_token_and_empty_cache(self):
        c = replace(self.c, pu='spatial', segments=4)
        q, k, v, _ = self.inputs(c, 35)
        cache = KVCache(c, 2)
        self.assertFalse(attention(q, cache)[0].any())
        for t in range(35):
            cache.append(k[:, :, t:t+1], v[:, :, t:t+1])
            self.close(attention(q, cache)[0], reference(q, k[:, :, :t+1], v[:, :, :t+1]))
