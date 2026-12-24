import unittest
from dataclasses import replace

import torch

from att_dram.functional.config import Config, settings

SPEC = settings()
BASE = Config(**SPEC['hardware'])
MODES = [('fixed', 1), ('temporal', 1)] + [('spatial', n) for _, n in BASE.spatial_modes]


class TestBase(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(SPEC['validation']['seeds'][0])
        self.c = replace(BASE, heads=10, kv_heads=2, dim=19)

    def inputs(self, c, length, batch=2):
        def half(*s):
            return torch.randn(*s).half()
        kv = (batch, c.kv_heads, length, c.dim)
        return half(batch, c.heads, c.dim), half(*kv), half(*kv), torch.rand(batch, length) > 0.2

    def close(self, value, expected, weight='fp32'):
        torch.testing.assert_close(value.double(), expected.double(), **SPEC['tolerances'][weight])
