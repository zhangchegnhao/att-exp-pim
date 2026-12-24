"""Discrete-event resources. All intervals are half-open, measured in PU clocks."""
from dataclasses import dataclass
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parents[1]
DEFAULT = BASE / 'configs/microarchitecture_validation.yaml'


def config(path=DEFAULT):
    return yaml.safe_load(Path(path).read_text())


def ceil(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class HW:
    lanes: int
    dim: int
    block: int
    tile: int
    word: int
    bw: int
    latency: int
    read_ii: int
    outstanding: int
    prefetch: int
    latch: int
    frequency_mhz: int
    mul: int
    add: int
    mul_ii: int
    tree_ii: int
    tap_delay: int
    feedback: int
    dots: int
    partials: int
    buffers: int
    rf_ports: int
    rf_width: int
    rf_load: int
    access: int
    acc_banks: int
    result_ports: int
    result_width: int
    retire_queue: int
    ideal_ports: bool
    warm: bool

    def __post_init__(self):
        for k, x in vars(self).items():
            if k not in ('ideal_ports', 'warm') and (type(x) is not int or x < 1):
                raise ValueError(k)
        if self.block % self.tile or self.word % 2 or self.lanes & (self.lanes - 1):
            raise ValueError('invalid tile, word or lane alignment')
        if self.result_width % 4 or self.rf_width % 2:
            raise ValueError('invalid port width')


@dataclass(frozen=True)
class Mode:
    pu: str
    r: int

    def __post_init__(self):
        if (self.pu not in ('fixed', 'temporal', 'spatial') or self.r < 1 or
                self.r & (self.r - 1) or self.pu == 'fixed' and self.r != 1):
            raise ValueError('invalid PU mode')

    @property
    def parallel(self):
        return self.r if self.pu == 'spatial' else 1

    @property
    def label(self):
        return self.pu[0].upper() + str(self.r)


class Bus:
    """In-order request port, bounded misses, return FIFO and pinned latch slots."""
    def __init__(self, hw, emit):
        self.h, self.emit = hw, emit
        self.sent, self.done, self.promoted = [], [], []
        self.free = [0] * hw.latch
        self.last = 0
        self.bytes = 0
        self.blocked = 0

    def fetch(self, slot, useful, tag):
        h = self.h
        i = len(self.sent)
        req = max(self.sent[-1] + h.read_ii if i else 0,
                  self.done[i-h.outstanding] if i >= h.outstanding else 0)
        start = max(req+h.latency, self.last)
        # A FIFO credit is held from first returning beat to latch promotion.
        credit = self.promoted[i-h.prefetch] if i >= h.prefetch else 0
        self.blocked += max(0, credit-start)
        start = max(start, credit)
        done = start + ceil(h.word, h.bw)
        ready = max(done, self.free[slot], self.promoted[-1]+1 if i else 0)
        assert start >= self.last and (done-start)*h.bw >= h.word
        self.sent.append(req)
        self.done.append(done)
        self.promoted.append(ready)
        self.last = done
        self.bytes += useful*2
        self.emit('fetch', req, 1, tag, i)
        self.emit('transfer', start, done-start, tag, i)
        self.emit('ready', ready, 1, tag, i)
        return ready


class Port:
    """Reserve a striped resource with independent service time and latency."""
    def __init__(self, capacity, ideal):
        self.capacity, self.ideal = capacity, ideal
        self.until = self.traffic = 0

    def beats(self, amount):
        return 1 if self.ideal else ceil(amount, self.capacity)

    def book(self, start, amount):
        beats = self.beats(amount)
        if not self.ideal:
            assert start >= self.until and amount <= beats*self.capacity
            self.until = start+beats
        self.traffic += amount
        return start+beats


STALLS = ('memory', 'operand', 'raw', 'reduction', 'buffer_read', 'buffer_write',
          'backpressure', 'fill', 'drain', 'merge', 'multiplier', 'context')
