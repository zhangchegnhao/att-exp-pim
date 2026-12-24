from collections import defaultdict

import torch

from .smu import empty, fold, pairwise


def normalize(state):
    # All-masked heads retain the canonical empty numerator of zero.
    return state.o / state.l.masked_fill(state.l == 0, 1).unsqueeze(-1)


def hierarchy(blocks, addresses, c, trace=False):
    """Keep every intermediate unnormalized, including each PCH's output."""
    banks = defaultdict(list)
    for addr, state in zip(addresses, blocks, strict=True):
        banks[addr[:3]].append(state)
    bg = defaultdict(dict)
    for (p, g, bank), local in banks.items():
        bg[p, g][bank] = fold(local, c.smu_lanes, c.optimized)
    example = blocks[0]
    identity = empty(example.l.size(0), c.dim, example.kv, example.heads)
    pch = defaultdict(list)
    for (p, g), group in sorted(bg.items()):
        # Adjacent bank pairs reuse bank SMUs. An odd last bank advances.
        leaves = [group.get(i, identity) for i in range(c.banks)]
        pch[p].append(pairwise(leaves, c.smu_lanes, c.optimized))
    partials = [pairwise(group, c.srnu_lanes, c.optimized) for group in pch.values()]
    result = pairwise(partials, c.srnu_lanes, c.optimized)
    alternate = {}
    if trace:
        # Finish each intermediate cut with a flat fold to compare like outputs.
        alternate = {
            'forward': fold(blocks, c.smu_lanes, c.optimized),
            'reverse': fold(reversed(blocks), c.smu_lanes, c.optimized),
            'tree': pairwise(blocks, c.smu_lanes, c.optimized),
            'bank': fold([s for group in bg.values() for s in group.values()], c.smu_lanes, c.optimized),
            'bg': fold([s for group in pch.values() for s in group], c.srnu_lanes, c.optimized),
            'ordinary': hierarchy(blocks, addresses, ordinary_config(c))[0],
        }
    return result, alternate


def ordinary_config(c):
    from dataclasses import replace
    return replace(c, optimized=False)
