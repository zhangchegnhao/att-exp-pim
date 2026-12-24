"""Calibration gates. Replay the issued segments with the ATT-EXP-00 arithmetic."""
import csv
import json
import math
from dataclasses import replace

import torch

from att_dram.experiments.audit import sha
from att_dram.experiments.cases import matrix, inputs
from att_dram.experiments.metrics import metrics
from att_dram.functional.attention import attention
from att_dram.functional.kv_layout import KVCache
from att_dram.functional.pu import tree, accumulate
from att_dram.functional.reference import reference
from att_dram.functional.smu import State
from att_dram.functional.softmax import bg_softmax
from att_dram.functional.srnu import hierarchy, normalize
from .model import BASE, Mode, ceil
from .simulator import Phase, measure


def trio(r):
    return [Mode('fixed', 1), Mode('temporal', r), Mode('spatial', r)]


def replay(h, mode, g, buf, q, c):
    """Collect each issued vector by destination. Assert exact element coverage."""
    outputs = []
    valid = buf.valid[0].tolist()
    for phase in ('qk', 'pv'):
        plan = []
        Phase(h, mode, g, valid, phase, replay=plan).run()
        width = h.lanes // mode.parallel
        qk = phase == 'qk'
        rows, columns = (h.block, h.dim) if qk else (h.dim, h.block)
        covered = torch.zeros(g, rows, columns, dtype=torch.long)
        # Destination order within each dot comes from actual MAC issue order.
        sequence = {}
        idx = [[], [], [], [], []]
        for row, tile, off, heads, live, part in plan:
            for head in heads:
                key = head, row
                seq = sequence.setdefault(key, [])
                seq.append((tile, part))
                for x in live:
                    col = x if qk else off//h.tile*h.tile+x
                    for items, value in zip(idx, (head, row, col, len(seq)-1, col-off)):
                        items.append(value)
        head, row, col, slot, lane = map(torch.tensor, idx)
        covered.index_put_((head, row, col), torch.ones_like(head), accumulate=True)
        expected = buf.valid[0, :, None] if qk else buf.valid[0, None, :]
        assert torch.equal(covered, expected.long().expand_as(covered))
        if qk:
            op = buf.key[0, row, col]
            req = q[head, col]
        else:
            op = buf.read_value()[0, col//h.tile, row, col%h.tile]
            req = weights[0, 0, head, col]
        pattern = next(iter(sequence.values()))
        assert all(x == pattern for x in sequence.values())
        packed = torch.zeros(g, rows, len(pattern), width)
        packed[head, row, slot, lane] = op.float()*req.float()
        reduced = tree(packed)
        # Tile boundary writes FP32 and reloads it as the next initial sum.
        value = None
        for tile in sorted({p[0] for p in pattern}):
            order = [i for i, p in enumerate(pattern) if p[0] == tile]
            partials = {}
            for i in order:
                part = pattern[i][1]
                partials.setdefault(part, []).append(reduced[..., i])
            if value is not None:
                partials[0].insert(0, value)
            last = pattern[order[-1]][1]
            sums = [accumulate(torch.stack(partials[(last+i) % len(partials)], -1))
                    for i in range(len(partials))]
            value = accumulate(torch.stack(sums, -1))
        if qk:
            scores = value[None, None]/math.sqrt(h.dim)
            m, l, weights = bg_softmax(scores, buf.valid[:, None], c)
            outputs.extend((m[:, 0], l[:, 0]))
        else:
            outputs.append(value[None])
    return outputs


@torch.inference_mode()
def regress(spec, h):
    prev = BASE / 'results' / spec['previous']
    manifest = json.loads((prev/'manifest.json').read_text())
    old = manifest['configuration']
    for name, checksum in manifest['output_sha256'].items():
        assert sha(prev/name) == checksum, name
    for name, checksum in manifest['source_sha256'].items():
        assert sha(BASE.parent/name) == checksum, name
    with (prev/'pu_operation_count.csv').open() as stream:
        records = {int(r['case']):r for r in csv.DictReader(stream)}
    for i, case in enumerate(matrix(old), 1):
        c = case.c
        if (case.name, c.attention, c.weight) != ('baseline', 'GQA', 'fp16'):
            continue
        mode = Mode(c.pu, c.active)
        hw = replace(h, dim=c.dim, tile=c.tile, block=c.block, lanes=c.lanes, word=c.lanes*2)
        q, k, v, mask = inputs(case, old['validation'])
        cache = KVCache(c, 1).append(k, v, mask)
        previous, count, _ = attention(q, cache)
        y = torch.empty_like(previous)
        for j in range(c.kv_heads):
            heads = tuple(range(j*c.ratio, (j+1)*c.ratio))
            states, addresses = [], []
            for addr, buf in cache.blocks(j):
                values = replay(hw, mode, c.ratio, buf, q[0, list(heads)], c)
                states.append(State(j, heads, *values))
                addresses.append(addr)
            y[:, heads] = normalize(hierarchy(states, addresses, c)[0])
        a = metrics(y, reference(q,k,v,mask), old['tolerances'], 'fp16')
        b = metrics(y, reference(q,k,v,mask,torch.float32), old['tolerances'], 'fp16')
        sim = measure(hw, mode, c.ratio, case.length)
        totals = dict(macs=sim['macs']*c.kv_heads, kv_words=sim['kv_words']*c.kv_heads,
                      kv_bytes=sim['useful_kv_bytes']*c.kv_heads)
        assert totals == count.totals() == {key:int(records[i][key]) for key in totals}
        assert a['passed'] and b['passed'] and torch.equal(y, previous)
        yield dict(case=i, mode=mode.label, seed=case.seed, length=case.length, **totals,
                   bit_exact_00=torch.equal(y, previous), fp32_max=b['max_abs'], **a)


def calibrate(h, spec):
    v = spec['matrix']
    g = v['baseline_group']
    ideal = replace(h, feedback=1, ideal_ports=True, warm=True, bw=h.word)
    for mode in trio(v['max_active']):
        row = measure(ideal, mode, g, h.block)
        reads = ceil(g, mode.r)*h.block*h.dim*4
        assert row['macs'] == 2*g*h.block*h.dim
        assert row['useful_kv_bytes'] == row['transferred_kv_bytes'] == reads
        assert row['issue_span'] == row['compute_lb'] == row['issues']
        assert row['total_cycles'] == row['warmup'] + row['issue_span'] + row['drain']
        yield dict(check='ideal', mode=mode.label, passed=True, **row)
        for n in (h.block+1, h.block*4+1):
            direct = measure(h, mode, g, n, cached=False)
            assert direct == measure(h, mode, g, n)
            yield dict(check=f'cached_{n}', mode=mode.label, passed=True, **direct)
