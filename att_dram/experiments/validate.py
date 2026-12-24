from collections import Counter
from dataclasses import asdict, replace
from math import ceil

import torch

from att_dram.functional.attention import attention
from att_dram.functional.config import Config
from att_dram.functional.kv_layout import KVCache
from att_dram.functional.reference import reference
from att_dram.functional.smu import State, empty, fold, pairwise
from att_dram.functional.srnu import normalize
from .cases import Case, inputs, matrix, modes
from .metrics import metrics


def metadata(i, case):
    c = case.c
    return dict(case=i, suite=case.name, seed=case.seed, distribution=case.distribution,
                attention=c.attention, heads=c.heads, kv_heads=c.kv_heads, ratio=c.ratio,
                dim=c.dim, length=case.length, batch=case.batch, block=c.block, tile=c.tile,
                banks=c.banks, bgs=c.bgs, token_pchs=c.token_pchs, pu=c.pu,
                segments=c.segments, weight=c.weight, round_sum=c.round_sum)


def layout_check(cache, k, v, mask):
    c = cache.c
    dk, dv, dm = cache.decode()
    errors = dict(k_errors=int((dk != k).sum()), v_errors=int((dv != v).sum()),
                  mask_errors=int((dm != mask).sum()))
    padding = 0
    for j in range(c.kv_heads):
        for i, (_, block) in enumerate(cache.blocks(j)):
            expected = mask[:, i*c.block:(i+1)*c.block]
            padding += int(block.valid[:, expected.size(1):].sum())
            errors['mask_errors'] += int((block.valid[:, :expected.size(1)] != expected).sum())
    pending = sum(b.pending is not None for b in cache.storage.values())
    return dict(**errors, blocks=len(cache.storage), pending=pending, valid_padding=padding,
                passed=not any(errors.values()) and padding == 0
                and len(cache.storage) == c.kv_heads * cache.nblocks
                and pending == (c.kv_heads if cache.length % c.tile else 0))


def operation_check(c, mask, count):
    # Independent count from logical token positions, without cache traversal.
    visits = c.kv_heads * ceil(c.ratio / c.active)
    valid = int(mask.sum())
    element_bytes = torch.empty((), dtype=torch.half).element_size()
    live_words = set()
    for batch, t in mask.nonzero().tolist():
        tile, within = divmod(t, c.tile)
        live_words.add((batch, tile, within // c.lanes))
    expected = dict(qk_macs=valid*c.heads*c.dim, pv_macs=valid*c.heads*c.dim,
                    k_words=valid*ceil(c.dim/c.lanes)*visits,
                    v_words=len(live_words)*c.dim*visits,
                    k_bytes=valid*c.dim*visits*element_bytes, v_bytes=valid*c.dim*visits*element_bytes)
    return dict(**asdict(count), **count.totals(), valid_tokens=valid, passed=asdict(count) == expected)


def smu_checks(base, seeds, tol):
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        for name, values in [('empty', []), ('single', [3.]), ('ties', [2., 2., 2.]),
                             ('underflow', [-1e6, 1e6, -1e6]),
                             ('negative', [-1e6, -1e6-1]), ('random', torch.randn(19, generator=g))]:
            s = torch.as_tensor(values).float()
            v = torch.randn(len(s), 2, base.dim, generator=g).half().float()
            z = empty(1, base.dim, 0, (0, 1))
            blocks = [z] + [State(0, z.heads, score.expand_as(z.m), torch.ones_like(z.l), x[None])
                            for score, x in zip(s, v)] + [z]
            ref = (s.double().softmax(0)[:, None, None] * v.double()).sum(0)[None]
            mass = (s.double() - s.max()).exp().sum() if len(s) else torch.tensor(0.)
            for order, states, reduce in [('forward', blocks, fold), ('reverse', blocks[::-1], fold),
                                          ('tree', blocks, pairwise)]:
                ordinary, fast = [reduce(states, base.smu_lanes, opt) for opt in (False, True)]
                delta = (normalize(ordinary) - normalize(fast)).abs().max().item()
                for method, state in [('ordinary', ordinary), ('optimized', fast)]:
                    result = metrics(normalize(state), ref, tol, 'fp32')
                    m_ok = (state.m == s.max()).all() if len(s) else state.m.isneginf().all()
                    l_ok = torch.allclose(state.l.double(), mass.double().expand_as(state.l), **tol['fp32'])
                    o_ok = torch.allclose(state.o.double(), ref * mass, **tol['fp32'])
                    result['passed'] &= bool(m_ok) and l_ok and o_ok
                    yield dict(seed=seed, scenario=name, order=order, method=method,
                               merge_delta=delta, max_ok=bool(m_ok), mass_ok=l_ok, numerator_ok=o_ok, **result)


def dynamic_checks(spec, base):
    v, tol = spec['validation'], spec['tolerances']
    for i, seed in enumerate(v['seeds']):
        pu, seg = modes(base)[i % len(modes(base))]
        for weight in v['weight_modes']:
            c = replace(base, heads=v['tail_heads'], kv_heads=v['tail_kv'], pu=pu,
                        segments=seg, weight=weight)
            case = Case('append', c, seed, max(v['append_lengths']), max(v['batches']), 'masked')
            q, k, val, mask = inputs(case, v)
            mask[:, torch.tensor(v['append_lengths']) - 1] = True
            cache = KVCache(c, case.batch)
            start = 0
            for n in v['append_lengths']:
                if n <= start:
                    raise ValueError('append_lengths must increase')
                cache.append(k[:, :, start:n], val[:, :, start:n], mask[:, start:n])
                prefix = k[:, :, :n], val[:, :, :n], mask[:, :n]
                check = layout_check(cache, *prefix)
                y, counts, _ = attention(q, cache)
                result = metrics(y, reference(q, *prefix), tol, weight)
                result['passed'] &= check['passed'] and operation_check(c, prefix[-1], counts)['passed']
                yield dict(seed=seed, pu=pu, segments=seg, weight=weight, length=n, added=n-start,
                           layout_ok=check['passed'], pending=check['pending'], **result)
                start = n


@torch.inference_mode()
def run(spec):
    tol, base = spec['tolerances'], Config(**spec['hardware'])
    tables = dict(functional_validation=[], numerical_error=[], pu_operation_count=[],
                  kv_layout_validation=[], hierarchical_reduction=[],
                  smu_validation=list(smu_checks(base, spec['validation']['seeds'], tol)),
                  dynamic_kv_validation=list(dynamic_checks(spec, base)))
    for i, case in enumerate(matrix(spec), 1):
        c = case.c
        meta = metadata(i, case)
        q, k, v, mask = inputs(case, spec['validation'])
        cache = KVCache(c, case.batch).append(k, v, mask)
        layout = layout_check(cache, k, v, mask)
        tables['kv_layout_validation'].append(dict(**meta, **layout))
        gold = reference(q, k, v, mask)
        single = reference(q, k, v, mask, torch.float32)
        out, count, other = attention(q, cache, case.trace)
        ops = operation_check(c, mask, count)
        tables['pu_operation_count'].append(dict(**meta, **ops))
        for name, ref in [('fp64', gold), ('fp32', single)]:
            rows = metrics(out, ref, tol, c.weight, by_head=True)
            for idx, row in enumerate(rows):
                b, h = divmod(idx, c.heads)
                tables['numerical_error'].append(dict(case=i, batch_id=b, head=h, kv_head=h//c.ratio,
                                                      weight=c.weight, reference=name, **row))
        result = metrics(out, gold, tol, c.weight)
        fp32 = metrics(out, single, tol, c.weight)
        loads = Counter(a[:3] for a in cache.storage)
        for order, y in {'pch': out, **other}.items():
            tables['hierarchical_reduction'].append(dict(**meta, order=order, active_banks=len(loads),
                active_bgs=len({a[:2] for a in loads}), active_pchs=len({a[0] for a in loads}),
                max_bank_blocks=max(loads.values()), delta_to_pch=(out-y).abs().max().item(),
                **metrics(y, gold, tol, c.weight)))
        ok = result.pop('passed')
        tables['functional_validation'].append(dict(**meta, **result, fp64_ok=ok, fp32_ok=fp32['passed'],
            fp32_max_abs=fp32['max_abs'], reference_gap=(single-gold).abs().max().item(),
            layout_ok=layout['passed'], counts_ok=ops['passed'],
            passed=ok and fp32['passed'] and ops['passed'] and layout['passed']))
    return tables
