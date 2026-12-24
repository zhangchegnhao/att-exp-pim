"""Qwen3 SwiGLU one-expert layouts and byte/cycle accounting."""
from __future__ import annotations

import argparse
import json
import math
import torch

HIDDEN, INTERMEDIATE, BANKS, LANES = 2048, 768, 4, 64


def swiglu(x, wg, wu, wd, dtype=torch.float32):
    """Full expert. For FP16, products accumulate in FP32, then outputs round to FP16."""
    acc = torch.float32
    x, wg, wu, wd = (v.to(dtype) for v in (x, wg, wu, wd))
    g = wg.to(acc) @ x.to(acc)
    u = wu.to(acc) @ x.to(acc)
    if dtype == torch.float16:
        g, u = g.to(dtype).to(acc), u.to(dtype).to(acc)
    z = torch.nn.functional.silu(g) * u
    if dtype == torch.float16:
        z = z.to(dtype).to(acc)
    y = wd.to(acc) @ z
    return y.to(dtype)


def layout_a(x, wg, wu, wd, banks=BANKS, dtype=torch.float32):
    """Partition hidden outputs, compute local Z, then reduce partial Down outputs."""
    width = INTERMEDIATE // banks
    x, wg, wu, wd = (v.to(dtype) for v in (x, wg, wu, wd))
    acc = torch.float32
    partials = []
    for b in range(banks):
        sl = slice(b * width, (b + 1) * width)
        g = wg[sl].to(acc) @ x.to(acc)
        u = wu[sl].to(acc) @ x.to(acc)
        if dtype == torch.float16:
            g, u = g.to(dtype).to(acc), u.to(dtype).to(acc)
        z = torch.nn.functional.silu(g) * u
        if dtype == torch.float16:
            z = z.to(dtype).to(acc)
        partials.append(wd[:, sl].to(acc) @ z)
    return torch.stack(partials).sum(0).to(dtype)


def layout_b(x, wg, wu, wd, banks=BANKS, dtype=torch.float32):
    """Partition Gate/Up outputs, all-gather Z, then partition Down output rows."""
    width = INTERMEDIATE // banks
    output_width = HIDDEN // banks
    x, wg, wu, wd = (v.to(dtype) for v in (x, wg, wu, wd))
    acc = torch.float32
    shards = []
    for b in range(banks):
        sl = slice(b * width, (b + 1) * width)
        g = wg[sl].to(acc) @ x.to(acc)
        u = wu[sl].to(acc) @ x.to(acc)
        if dtype == torch.float16:
            g, u = g.to(dtype).to(acc), u.to(dtype).to(acc)
        z = torch.nn.functional.silu(g) * u
        shards.append(z.to(dtype) if dtype == torch.float16 else z)
    z = torch.cat(shards).to(acc)
    pieces = []
    for b in range(banks):
        rows = slice(b * output_width, (b + 1) * output_width)
        part = wd[rows].to(acc) @ z
        pieces.append(part.to(dtype) if dtype == torch.float16 else part)
    return torch.cat(pieces)


def metrics(ref, value):
    diff = (ref.float() - value.float()).abs()
    denom = ref.float().norm()
    return {
        "max_abs_error": diff.max().item(),
        "mean_abs_error": diff.mean().item(),
        "relative_error": (diff.norm() / denom.clamp_min(torch.finfo(torch.float32).tiny)).item(),
        "allclose": bool(torch.allclose(ref.float(), value.float(), rtol=2e-2, atol=2e-2)),
    }


def theoretical():
    params = 3 * HIDDEN * INTERMEDIATE
    per_bank = params // BANKS
    return {
        "parameters": params,
        "weight_bytes_fp16": params * 2,
        "weight_mib_fp16": params * 2 / 2**20,
        "per_bank_weight_mib_fp16": per_bank * 2 / 2**20,
        "per_bank_intermediate": INTERMEDIATE // BANKS,
        "layout_b_per_bank_output": HIDDEN // BANKS,
        "input_bytes_fp16": HIDDEN * 2,
        "z_bytes_fp16": INTERMEDIATE * 2,
        "layout_a_reduction_bytes_fp32": HIDDEN * (BANKS - 1) * 4,
        "layout_b_remote_all_gather_bytes_fp16": INTERMEDIATE * (BANKS - 1) * 2,
        "ideal_broadcast_payload_bytes_fp16": INTERMEDIATE * 2,
        "cycles_gate": math.ceil((INTERMEDIATE // BANKS) * HIDDEN / LANES),
        "cycles_up": math.ceil((INTERMEDIATE // BANKS) * HIDDEN / LANES),
        "cycles_down": math.ceil(HIDDEN * (INTERMEDIATE // BANKS) / LANES),
        "cycles_total": 3 * math.ceil((INTERMEDIATE // BANKS) * HIDDEN / LANES),
    }


def run(seed=20261215):
    torch.manual_seed(seed)
    x = torch.randn(HIDDEN)
    wg = torch.randn(INTERMEDIATE, HIDDEN) / HIDDEN**0.5
    wu = torch.randn(INTERMEDIATE, HIDDEN) / HIDDEN**0.5
    wd = torch.randn(HIDDEN, INTERMEDIATE) / INTERMEDIATE**0.5
    result = {"seed": seed, "theoretical": theoretical(), "layouts": {}}
    for label, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        ref = swiglu(x, wg, wu, wd, dtype)
        result["layouts"][label] = {}
        for name, fn in (("A", layout_a), ("B", layout_b)):
            result["layouts"][label][name] = metrics(ref, fn(x, wg, wu, wd, dtype=dtype))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()
    print(json.dumps(run(args.seed), indent=2))
