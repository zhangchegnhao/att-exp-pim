from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class State:
    kv: int
    heads: tuple
    m: torch.Tensor
    l: torch.Tensor
    o: torch.Tensor

    def select(self, index):
        return State(self.kv, self.heads, self.m[:, index], self.l[:, index], self.o[:, index])


def empty(batch, dim, kv, heads):
    shape = (batch, len(heads))
    return State(kv, heads, torch.full(shape, -torch.inf), torch.zeros(shape),
                 torch.zeros(*shape, dim))


def merge(a, b, lanes, optimized=True):
    if (a.kv, a.heads, a.o.shape) != (b.kv, b.heads, b.o.shape):
        raise ValueError("cannot mix state identities or shapes")
    m = torch.maximum(a.m, b.m)
    # Substitute finite arguments before subtraction for two empty inputs.
    both = (a.l != 0) & (b.l != 0)
    ma = a.m.masked_fill(~both, 0)
    mb = b.m.masked_fill(~both, 0)

    def groups(o):
        pad = -o.size(-1) % lanes
        return (F.pad(o, (0, pad)) if pad else o).unflatten(-1, (-1, lanes))

    x, y = groups(a.o), groups(b.o)
    if optimized:
        high = ma >= mb
        gamma = torch.exp(-(ma - mb).abs())
        l = torch.addcmul(torch.where(high, a.l, b.l), gamma, torch.where(high, b.l, a.l))
        high = high[..., None, None]
        o = torch.addcmul(torch.where(high, x, y), gamma[..., None, None], torch.where(high, y, x))
    else:
        top = torch.maximum(ma, mb)
        alpha, beta = (ma - top).exp(), (mb - top).exp()
        l = a.l * alpha + b.l * beta
        o = x * alpha[..., None, None] + y * beta[..., None, None]
    # Empty states have zero mass and numerator. Explicit per-head bypass.
    l = torch.where(both, l, torch.where(a.l == 0, b.l, a.l))
    o = torch.where(both[..., None], o.flatten(-2)[..., :a.o.size(-1)],
                    torch.where((a.l == 0)[..., None], b.o, a.o))
    return State(a.kv, a.heads, m, l, o)


def fold(states, lanes, optimized=True):
    it = iter(states)
    acc = next(it)  # first-block bypass
    for s in it:
        acc = merge(acc, s, lanes, optimized)
    return acc


def pairwise(states, lanes, optimized=True):
    level = list(states)
    if not level:
        raise ValueError("empty tree")
    while len(level) > 1:
        pairs = [merge(level[i], level[i+1], lanes, optimized)
                 for i in range(0, len(level)-1, 2)]
        level = pairs + (level[-1:] if len(level) % 2 else [])
    return level[0]
