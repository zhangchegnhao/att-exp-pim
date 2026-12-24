"""Independent single-token decode. Q [B,H,D], KV [B,J,L,D], valid [B,L]."""
import math

import torch


def reference(q, k, v, valid=None, dtype=torch.float64):
    b, h, d = q.shape
    bk, j, length, dk = k.shape
    if ((bk, dk) != (b, d) or k.shape != v.shape or j < 1 or h % j
            or dtype not in (torch.float64, torch.float32)):
        raise ValueError("shape, group or precision mismatch")
    if any(x.dtype != torch.float16 for x in (q, k, v)):
        raise ValueError("quantize inputs once to FP16")
    if valid is None:
        valid = torch.ones((b, length), dtype=torch.bool)
    if valid.shape != (b, length) or valid.dtype != torch.bool:
        raise ValueError("invalid mask")
    if not length:
        return torch.zeros_like(q, dtype=dtype)
    # Each contiguous group of H/J queries attends to one KV matrix.
    queries = q.to(dtype).reshape(b, j, h // j, d)
    scores = queries @ k.to(dtype).transpose(-2, -1) / math.sqrt(d)
    mask = valid[:, None, None, :]
    scores.masked_fill_(~mask, -torch.inf)
    scores.masked_fill_(~mask.any(-1, keepdim=True), 0)
    p = torch.softmax(scores, -1).masked_fill_(~mask, 0)
    return (p @ v.to(dtype)).reshape(b, h, d)
