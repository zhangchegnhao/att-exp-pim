from dataclasses import replace

import torch

from att_dram.functional.mapping import locate
from att_dram.functional.smu import State
from att_dram.functional.srnu import hierarchy, normalize
from att_dram.tests.common import TestBase


class Reduction(TestBase):
    def test_uneven_pch_mass_and_odd_tree(self):
        c = replace(self.c, kv_heads=1, token_pchs=2, bgs=2, banks=3)
        values = torch.arange(17).float()
        states = [State(0, (0,), torch.zeros(1, 1), torch.ones(1, 1), x.expand(1, 1, c.dim))
                  for x in values]
        addresses = [locate(c, 0, i) for i in range(len(values))]
        final, alternatives = hierarchy(states, addresses, c, True)
        self.assertEqual(final.l.item(), 17)
        self.assertEqual(final.o[0, 0, 0].item(), values.sum())
        for state in [final, *alternatives.values()]:
            self.close(normalize(state), values.mean().expand_as(state.o))
