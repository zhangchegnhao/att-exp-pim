from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Callable


class EventQueue:
    """Stable event queue. Completion callbacks at the same cycle follow insertion order."""

    def __init__(self):
        self._heap = []
        self._sequence = itertools.count()
        self.now = 0

    def push(self, cycle: int, callback: Callable[[], None], label: str = ""):
        if cycle < self.now:
            raise ValueError("cannot schedule an event in the past")
        heapq.heappush(self._heap, (cycle, next(self._sequence), label, callback))

    def __bool__(self):
        return bool(self._heap)

    def due_now(self):
        return bool(self._heap) and self._heap[0][0]==self.now

    def advance(self):
        self.now = self._heap[0][0]
        while self._heap and self._heap[0][0] == self.now:
            heapq.heappop(self._heap)[3]()



@dataclass
class BufferState:
    bank_id: int
    name: str
    capacity: int
    allocated: int = 0
    reserved: int = 0
    peak_occupied: int = 0
    peak_allocated: int = 0
    trace: list[dict] = field(default_factory=list)

    @property
    def occupied(self):
        return self.allocated

    @property
    def available(self):
        return self.capacity - self.allocated - self.reserved

    def _record(self, cycle, event):
        self.peak_occupied = max(self.peak_occupied, self.allocated)
        self.peak_allocated = max(self.peak_allocated, self.allocated + self.reserved)
        self.trace.append({
            "cycle": cycle, "bank_id": self.bank_id, "buffer_name": self.name,
            "event": event, "allocated_bytes": self.allocated + self.reserved, "occupied_bytes": self.allocated,
            "reserved_bytes": self.reserved, "capacity_bytes": self.capacity,
            "peak_occupied_bytes": self.peak_occupied, "peak_allocated_bytes": self.peak_allocated,
        })
        if self.allocated < 0 or self.reserved < 0:
            raise AssertionError(f"negative occupancy in {self.name}")
        if self.allocated + self.reserved > self.capacity:
            raise BufferError(f"{self.name} overflow at cycle {cycle}: {self.allocated}+{self.reserved}>{self.capacity}")

    def allocate(self, amount, cycle, event="allocate"):
        self.allocated += amount
        self._record(cycle, event)

    def reserve(self, amount, cycle, event="reserve"):
        self.reserved += amount
        self._record(cycle, event)

    def commit(self, amount, cycle, event="commit"):
        self.reserved -= amount
        self.allocated += amount
        self._record(cycle, event)

    def release(self, amount, cycle, event="release"):
        self.allocated -= amount
        self._record(cycle, event)


def resource_union_cycles(intervals):
    """Length of the union of half-open cycle intervals."""
    if not any(b > a for a,b in intervals):
        return 0
    ordered = sorted((a, b) for a, b in intervals if b > a)
    total, left, right = 0, *ordered[0]
    for start, end in ordered[1:]:
        if start > right:
            total += right - left
            left, right = start, end
        else:
            right = max(right, end)
    return total + right - left


@dataclass
class WeightInterface:
    """Per-bank continuous supply, one disjoint matrix row segment per request."""
    peak: int
    bandwidth: int
    word: int
    free: int = 0
    penalty: int = 0

    @property
    def rate(self):
        return min(self.peak, self.bandwidth // self.word)

    def request(self, now, length):
        assert self.free <= now
        cycles = (length + self.rate - 1) // self.rate
        self.penalty += cycles - (length + self.peak - 1) // self.peak
        self.free = now + cycles
        return self.free
