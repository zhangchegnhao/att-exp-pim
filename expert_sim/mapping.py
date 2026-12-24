from __future__ import annotations

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class BankMapping:
    bank_id: int
    gate_rows: tuple[int, int]
    up_rows: tuple[int, int]
    down_rows: tuple[int, int]
    down_cols: tuple[int, int]


def tile_ranges(length: int, tile_size: int):
    return [(start, min(start + tile_size, length)) for start in range(0, length, tile_size)]


def make_mapping(hidden: int, intermediate: int, banks: int, layout: str):
    if hidden % banks or intermediate % banks:
        raise ValueError("dimensions must divide across banks")
    per_i, per_h = intermediate // banks, hidden // banks
    result = []
    for b in range(banks):
        result.append(BankMapping(
            bank_id=b,
            gate_rows=(b * per_i, (b + 1) * per_i),
            up_rows=(b * per_i, (b + 1) * per_i),
            down_rows=(b * per_h, (b + 1) * per_h) if layout.upper() == "B" else (0, hidden),
            down_cols=(0, intermediate) if layout.upper() == "B" else (b * per_i, (b + 1) * per_i),
        ))
    return result


def expert_counts(hidden: int, intermediate: int, banks: int, gate_up_tile_size: int = 16):
    macs_per_bank = 3 * hidden * intermediate // banks
    return {
        "parameters": 3 * hidden * intermediate,
        "macs": 3 * hidden * intermediate,
        "macs_per_bank": macs_per_bank,
        "gate_up_tiles_per_bank": ceil((intermediate // banks) / gate_up_tile_size),
    }
