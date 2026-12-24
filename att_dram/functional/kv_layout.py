"""Sparse physical blocks. Batch is an independent address namespace."""
from dataclasses import dataclass

import torch

from .mapping import locate


@dataclass
class Block:
    key: torch.Tensor             # [batch, token, feature]
    value: torch.Tensor           # [batch, tile, feature, token within tile]
    valid: torch.Tensor           # [batch, token]
    pending: torch.Tensor | None = None
    pending_tile: int | None = None

    def read_value(self):
        if self.pending is None:
            return self.value
        out = self.value.clone()
        out[:, self.pending_tile] = self.pending.transpose(-1, -2)
        return out


class KVCache:
    def __init__(self, config, batch):
        self.c = config
        self.batch = batch
        self.length = 0
        self.storage = {}

    @property
    def nblocks(self):
        return (self.length + self.c.block - 1) // self.c.block

    def address(self, kv, token, feature):
        """Return physical block and K/V element offsets within a batch."""
        c = self.c
        if token < 0 or not 0 <= feature < c.dim:
            raise IndexError((token, feature))
        block, t = divmod(token, c.block)
        tile, i = divmod(t, c.tile)
        return locate(c, kv, block), t * c.dim + feature, (tile * c.dim + feature) * c.tile + i

    def allocate(self):
        b, c = self.batch, self.c
        return Block(torch.zeros(b, c.block, c.dim, dtype=torch.half),
                     torch.zeros(b, c.block // c.tile, c.dim, c.tile, dtype=torch.half),
                     torch.zeros(b, c.block, dtype=torch.bool))

    def append(self, k, v, valid=None):
        c = self.c
        n = k.size(2)
        if (k.shape != (self.batch, c.kv_heads, n, c.dim) or k.shape != v.shape
                or k.dtype != torch.half or v.dtype != torch.half):
            raise ValueError("invalid K/V")
        if valid is None:
            valid = torch.ones(self.batch, n, dtype=torch.bool)
        if valid.shape != (self.batch, n) or valid.dtype != torch.bool:
            raise ValueError("invalid mask")
        pos = 0
        while pos < n:
            block, t = divmod(self.length, c.block)
            tile, i = divmod(t, c.tile)
            count = min(c.tile - i, n - pos)
            src = slice(pos, pos + count)
            dst = slice(t, t + count)
            for j in range(c.kv_heads):
                addr = locate(c, j, block)
                if addr not in self.storage:
                    self.storage[addr] = self.allocate()
                buf = self.storage[addr]
                buf.key[:, dst] = k[:, j, src]
                buf.valid[:, dst] = valid[:, src]
                if i == 0:
                    buf.pending_tile = tile
                    buf.pending = k.new_zeros(self.batch, c.tile, c.dim)
                buf.pending[:, i:i+count] = v[:, j, src]
                if i + count == c.tile:
                    buf.value[:, tile] = buf.pending.transpose(1, 2)
                    buf.pending = buf.pending_tile = None
            pos += count
            self.length += count
        return self

    def blocks(self, kv):
        for index in range(self.nblocks):
            addr = locate(self.c, kv, index)
            yield addr, self.storage[addr]

    def decode(self):
        c = self.c
        k = torch.empty(self.batch, c.kv_heads, self.nblocks * c.block, c.dim, dtype=torch.half)
        v = torch.empty_like(k)
        mask = torch.empty(self.batch, self.nblocks * c.block, dtype=torch.bool)
        for j in range(c.kv_heads):
            for i, (_, buf) in enumerate(self.blocks(j)):
                sl = slice(i * c.block, (i + 1) * c.block)
                k[:, j, sl] = buf.key
                v[:, j, sl] = buf.read_value().transpose(-1, -2).flatten(1, 2)
                mask[:, sl] = buf.valid
        return k[:, :, :self.length], v[:, :, :self.length], mask[:, :self.length]
