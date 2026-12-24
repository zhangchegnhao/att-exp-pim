"""Vectorize independent batches, blocks and rows, keeping word and lane semantics."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Counts:
    qk_macs: int = 0
    pv_macs: int = 0
    k_words: int = 0
    v_words: int = 0
    k_bytes: int = 0
    v_bytes: int = 0

    def totals(self):
        return dict(macs=self.qk_macs + self.pv_macs, kv_words=self.k_words + self.v_words,
                    kv_bytes=self.k_bytes + self.v_bytes)


def tree(x):
    """Adjacent pairs, independently within each lane segment."""
    while x.size(-1) > 1:
        x = x[..., 0::2] + x[..., 1::2]
    return x.squeeze(-1)


def words(x, lanes):
    if x.size(-1) % lanes:
        x = F.pad(x, (0, -x.size(-1) % lanes))
    return x.unflatten(-1, (-1, lanes))


def accumulate(parts):
    # Sequential FP32 accumulation of reduced segments in physical word order.
    out = parts[..., 0]
    for part in parts.unbind(-1)[1:]:
        out = out + part
    return out


class FixedPU:
    def __init__(self, c, counts):
        self.c = c
        self.counts = counts

    def array(self, operand, context):
        # [B,N,rows,W,L] x [B,N,H,1,W,L] -> [B,N,H,rows]
        if context.size(2) != 1:
            raise ValueError("fixed PU has a single head context")
        return accumulate(tree(operand.float().unsqueeze(2) * context.float()))

    def qk(self, q, k, mask):
        # K [B,N,C,D], Q [B,H,D]. Inactive rows do not issue reads.
        n = int(mask.sum())
        c = self.c
        self.counts.qk_macs += n * c.dim * q.size(1)
        self.counts.k_bytes += n * c.dim * k.element_size()
        self.counts.k_words += n * ((c.dim + c.lanes - 1) // c.lanes)
        operand = words(k.masked_fill(~mask[..., None], 0), c.lanes)
        return self.array(operand, words(q[:, None, :, None, :], c.lanes))

    def pv(self, weights, v, mask):
        # Read each [tile,feature,:] directly, without decoding to token-major.
        c = self.c
        n = int(mask.sum())
        enabled = mask.unflatten(-1, (-1, c.tile))
        self.counts.pv_macs += n * c.dim * weights.size(2)
        self.counts.v_bytes += n * c.dim * v.element_size()
        self.counts.v_words += int(words(enabled, c.lanes).any(-1).sum()) * c.dim
        operand = words(v.masked_fill(~enabled.unsqueeze(-2), 0), c.lanes)
        operand = operand.transpose(2, 3).flatten(3, 4)
        w = weights.masked_fill(~mask.unsqueeze(2), 0).unflatten(-1, (-1, c.tile))
        return self.array(operand, words(w, c.lanes).flatten(-3, -2).unsqueeze(3))


class TemporalPU(FixedPU):
    def array(self, operand, context):
        if context.size(2) > self.c.max_active:
            raise ValueError("latch context overflow")
        # Each [B,N,row] has one latched FP16 word, held across head visits.
        acc = [None] * context.size(2)
        for word, latch in enumerate(operand.unbind(-2)):
            data = latch.float()
            for head, request in enumerate(context[..., word, :].unbind(2)):
                part = tree(data * request.float())
                acc[head] = part if acc[head] is None else acc[head] + part
        return torch.stack(acc, 2)


class SpatialPU(FixedPU):
    def array(self, operand, context):
        heads = context.size(2)
        segments = self.c.segments
        if heads > segments:
            raise ValueError("segmented tree context overflow")
        # Tail slots are zero-filled and discarded before returning head states.
        if heads < segments:
            context = F.pad(context, (0, 0, 0, 0, 0, 0, 0, segments - heads))
        width = self.c.lanes // segments
        # Each subword is broadcast to all segments. Segment h owns lanes
        # [h*width,(h+1)*width) and never reduces across the head axis.
        data = operand.float().unflatten(-1, (segments, width)).unsqueeze(2)
        requests = context.float().unflatten(-1, (segments, width))
        partial = tree(data * requests)
        return accumulate(partial.flatten(-2))[:, :, :heads]


def make_pu(c, counts):
    return {'fixed': FixedPU, 'temporal': TemporalPU, 'spatial': SpatialPU}[c.pu](c, counts)
