import torch

from att_dram.experiments.metrics import metrics
from att_dram.tests.common import SPEC, TestBase


class Metrics(TestBase):
    def test_nonfinite_and_elementwise_rejection(self):
        vals = torch.tensor([[[0., 0.], [0., 0.1], [float('nan'), float('inf')]]])
        rows = metrics(vals, torch.zeros_like(vals), SPEC['tolerances'], 'fp32', by_head=True)
        self.assertEqual([r['passed'] for r in rows], [True, False, False])
        self.assertEqual(rows[0]['cosine'], 1)
        self.assertEqual(rows[1]['cosine'], 0)
        self.assertEqual(rows[2]['nan_count'], 1)
        self.assertEqual(rows[2]['inf_count'], 1)
