from typing import NamedTuple


class Location(NamedTuple):
    pch: int
    bg: int
    bank: int
    slot: int


def locate(c, kv, block):
    """One ACG per KV group, or interleaved ACGs for a single shared KV."""
    if not 0 <= kv < c.kv_heads or block < 0:
        raise IndexError((kv, block))
    if c.attention == 'MQA':
        slot, acg = divmod(block, c.bgs * c.token_pchs)
        slot, bank = divmod(slot, c.banks)
    else:
        acg = kv
        slot, bank = divmod(block, c.banks)
    pch, bg = divmod(acg, c.bgs)
    return Location(pch, bg, bank, slot)


def contexts(c, kv):
    start = kv * c.ratio
    for offset in range(0, c.ratio, c.active):
        yield tuple(range(start + offset, start + min(offset + c.active, c.ratio)))
