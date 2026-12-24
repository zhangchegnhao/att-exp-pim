from dataclasses import replace

import torch

from att_dram.functional.kv_layout import KVCache
from att_dram.functional.mapping import locate
from att_dram.tests.common import TestBase


class Layout(TestBase):
    def test_physical_offsets_and_cyclic_banks(self):
        c = replace(self.c, banks=3, bgs=1)
        _, k, v, mask = self.inputs(c, 135)
        cache = KVCache(c, 2).append(k, v, mask)
        self.assertEqual(len(cache.storage), 2 * 5)
        for j in range(c.kv_heads):
            for t in range(cache.length):
                addr, ko, vo = cache.address(j, t, 7)
                self.assertEqual(addr, (j, 0, t // 32 % 3, t // 96))
                self.assertEqual(ko, t % 32 * c.dim + 7)
                self.assertEqual(vo, ((t // 16 % 2) * c.dim + 7) * 16 + t % 16)
                buf = cache.storage[addr]
                self.assertTrue(torch.equal(buf.key[0].flatten()[ko], k[0, j, t, 7]))
                self.assertTrue(torch.equal(buf.read_value()[0].flatten()[vo], v[0, j, t, 7]))
        self.assertFalse(buf.valid[:, 7:].any())

    def test_incremental_tile_and_read_bypass(self):
        c = self.c
        _, k, v, mask = self.inputs(c, 67)
        cache = KVCache(c, 2)
        for i in range(67):
            cache.append(k[:, :, i:i+1], v[:, :, i:i+1], mask[:, i:i+1])
            buf = cache.storage[locate(c, 0, i // c.block)]
            self.assertEqual(buf.pending is None, (i + 1) % c.tile == 0)
            if buf.pending is not None:
                self.assertFalse(buf.value[:, buf.pending_tile].any())
            for actual, expected in zip(cache.decode(), (k[:, :, :i+1], v[:, :, :i+1], mask[:, :i+1])):
                self.assertTrue(torch.equal(actual, expected))

    def test_single_copy_mqa(self):
        c = replace(self.c, kv_heads=1, bgs=3, banks=3, token_pchs=2)
        addresses = [locate(c, 0, i) for i in range(36)]
        self.assertEqual(len(set(addresses)), 36)
        self.assertEqual(len({a[:3] for a in addresses}), 18)
        self.assertEqual(addresses[18], (0, 0, 0, 1))
