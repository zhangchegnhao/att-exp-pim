import math

import torch

from .mapping import contexts
from .pu import Counts, make_pu
from .smu import State
from .softmax import bg_softmax
from .srnu import hierarchy, normalize


def attention(q, cache, trace=False):
    """Decode using physical blocks. N vectorizes independent bank work items."""
    c = cache.c
    if q.shape != (cache.batch, c.heads, c.dim) or q.dtype != torch.half:
        raise ValueError("invalid query")
    counts = Counts()
    pu = make_pu(c, counts)
    out = torch.zeros_like(q, dtype=torch.float32)
    comparisons = {}
    if not cache.length:
        return out, counts, comparisons
    for j in range(c.kv_heads):
        addresses, buffers = zip(*cache.blocks(j))
        k = torch.stack([buf.key for buf in buffers], 1)
        v = torch.stack([buf.read_value() for buf in buffers], 1)
        mask = torch.stack([buf.valid for buf in buffers], 1)
        for heads in contexts(c, j):
            query = q[:, heads, :]
            scores = pu.qk(query, k, mask) / math.sqrt(c.dim)
            m, l, weights = bg_softmax(scores, mask, c)
            local = State(j, heads, m, l, pu.pv(weights, v, mask))
            blocks = [local.select(i) for i in range(cache.nblocks)]
            final, other = hierarchy(blocks, addresses, c, trace)
            out[:, heads, :] = normalize(final)
            for name, state in other.items():
                if name not in comparisons:
                    comparisons[name] = torch.empty_like(out)
                comparisons[name][:, heads, :] = normalize(state)
    return out, counts, comparisons
