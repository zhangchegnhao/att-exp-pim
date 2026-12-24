"""Paired inputs for mode comparisons, stratified boundaries and seeded sampling."""
from dataclasses import dataclass, replace
import random

import torch

from att_dram.functional.config import Config


@dataclass
class Case:
    name: str
    c: Config
    seed: int
    length: int
    batch: int
    distribution: str
    trace: bool = False


def modes(base):
    return [('fixed', 1), ('temporal', 1)] + [('spatial', s) for _, s in base.spatial_modes]


def cases(spec):
    base = Config(**spec['hardware'])
    v = spec['validation']
    seeds = v['seeds']
    options = modes(base)
    # Same FP16 tensors across all PU/precision/rounding choices for a geometry.
    for kv in dict.fromkeys([base.heads, base.kv_heads, 1]):
        for pu, seg in options:
            c = replace(base, kv_heads=kv, pu=pu, segments=seg)
            yield Case('baseline', c, seeds[0], v['default_length'], 1, 'normal')
            yield Case('rounding', replace(c, weight='fp16', round_sum=False),
                       seeds[0], v['default_length'], 1, 'normal')
    for i, length in enumerate(v['lengths']):
        c = replace(base, heads=v['long_heads'], kv_heads=1, dim=v['long_dim'],
                    pu='spatial', segments=base.spatial_modes[-1][1], token_pchs=v['cross_pchs'])
        yield Case('length', c, seeds[i % len(seeds)], length, 1, 'normal',
                   length >= v['long_from'])
    for i, r in enumerate(v['ratios']):
        h = max(v['heads'])
        if h % r:
            continue
        block = v['blocks'][i % len(v['blocks'])]
        tiles = [x for x in v['tiles'] if block % x == 0]
        pu, seg = options[i % len(options)]
        c = replace(base, heads=h, kv_heads=h//r, dim=v['dims'][i % len(v['dims'])],
                    block=block, tile=max(tiles), banks=v['banks'][i % len(v['banks'])],
                    pu=pu, segments=seg)
        yield Case('geometry', c, seeds[i % len(seeds)], v['default_length'],
                   v['batches'][i % len(v['batches'])], 'normal')
    for i, seed in enumerate(seeds):
        rng = random.Random(seed)
        for j, kind in enumerate(v['distributions']):
            pu, seg = options[(i+j) % len(options)]
            c = replace(base, pu=pu, segments=seg, banks=v['banks'][i % len(v['banks'])])
            if kind == 'tail':
                c = replace(c, heads=v['tail_heads'], kv_heads=v['tail_kv'],
                            pu='spatial', segments=base.spatial_modes[-1][1])
            elif kind == 'masked':
                c = replace(c, kv_heads=1, token_pchs=v['cross_pchs'])
            yield Case('stress', c, seed, v['default_length'], v['batches'][i % len(v['batches'])],
                       kind, kind in ('tail', 'masked', 'normal'))
        for _ in range(v['random_per_seed']):
            h = rng.choice(v['heads'])
            r = rng.choice([x for x in v['ratios'] if h % x == 0] + [h])
            block = rng.choice(v['blocks'])
            tile = rng.choice([x for x in v['tiles'] if block % x == 0])
            pu, seg = rng.choice(options)
            c = replace(base, heads=h, kv_heads=h//r, dim=rng.choice(v['dims']), block=block,
                        tile=tile, banks=rng.choice(v['banks']), pu=pu, segments=seg)
            length = rng.choice([x for x in v['lengths'] if x < v['long_from']])
            yield Case('random', c, rng.randrange(2**31), length, rng.choice(v['batches']),
                       rng.choice(['normal', 'masked', 'small', 'scaled']))


def matrix(spec):
    for case in cases(spec):
        if case.name == 'rounding':
            yield case
        else:
            for weight in spec['validation']['weight_modes']:
                yield replace(case, c=replace(case.c, weight=weight))


def inputs(case, v):
    c, b, n = case.c, case.batch, case.length
    kind = case.distribution
    g = torch.Generator().manual_seed(case.seed)
    scale = v['scales'].get(kind, 1.)
    shape = (b, c.kv_heads, n, c.dim)
    q = (torch.randn(b, c.heads, c.dim, generator=g) * scale).half()
    k = (torch.randn(*shape, generator=g) * scale).half()
    val = torch.randn(*shape, generator=g).half()
    mask = torch.ones(b, n, dtype=torch.bool)
    if kind == 'zero':
        q.zero_()
        k.zero_()
        val.zero_()
    elif kind == 'tied':
        k[:] = k[:, :, :1].clone()
    elif kind == 'empty':
        mask.zero_()
    elif kind == 'masked':
        mask = torch.rand(b, n, generator=g) >= v['mask_probability']
        if b > 1:
            mask[0].zero_()
    return q, k, val, mask
