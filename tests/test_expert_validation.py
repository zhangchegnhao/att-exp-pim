import torch
import unittest
from functional.expert_validation import (
    HIDDEN, INTERMEDIATE, layout_a, layout_b, swiglu, theoretical,
)


def tensors():
    torch.manual_seed(20261215)
    return (torch.randn(HIDDEN), torch.randn(INTERMEDIATE, HIDDEN) / HIDDEN**0.5,
            torch.randn(INTERMEDIATE, HIDDEN) / HIDDEN**0.5,
            torch.randn(HIDDEN, INTERMEDIATE) / INTERMEDIATE**0.5)


def check_theoretical_reference_values():
    t = theoretical()
    assert t["parameters"] == 4_718_592
    assert t["weight_mib_fp16"] == 9
    assert t["per_bank_weight_mib_fp16"] == 2.25
    assert t["per_bank_intermediate"] == 192
    assert t["layout_b_per_bank_output"] == 512
    assert t["input_bytes_fp16"] == 4096
    assert t["z_bytes_fp16"] == 1536
    assert t["layout_a_reduction_bytes_fp32"] == 24576
    assert t["layout_b_remote_all_gather_bytes_fp16"] == 4608
    assert t["ideal_broadcast_payload_bytes_fp16"] == 1536
    assert (t["cycles_gate"], t["cycles_up"], t["cycles_down"], t["cycles_total"]) == (
        6144, 6144, 6144, 18432
    )


def check_layouts_match_reference(dtype, rtol, atol):
    x, wg, wu, wd = tensors()
    ref = swiglu(x, wg, wu, wd, dtype)
    for actual in (layout_a(x, wg, wu, wd, dtype=dtype),
                   layout_b(x, wg, wu, wd, dtype=dtype)):
        assert torch.allclose(ref.float(), actual.float(), rtol=rtol, atol=atol)


class NumericalRegression(unittest.TestCase):
    def test_counts(self):
        check_theoretical_reference_values()

    def test_fp32(self):
        check_layouts_match_reference(torch.float32, 2e-5, 2e-4)

    def test_fp16(self):
        check_layouts_match_reference(torch.float16, 2e-2, 2e-2)
