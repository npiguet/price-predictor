"""A run-long memo of bounded size, evicting the least recently used entry.

A step-preparation worker keeps its memos for the whole training run, and a run
has several workers, each with its own copy. Unbounded, a memo keyed by card,
key or text grows with every card a worker has met, which the altered-card
records make tens of thousands (``docs/training-hot-paths.md`` § 6). Every value cached here is a pure function of
its key, so evicting one costs only its recomputation, never a different result.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")

_MISSING = object()


class BoundedCache(Generic[K, V]):
    """At most ``capacity`` entries; a lookup or a write makes its entry the
    most recent, and a write past the capacity evicts the least recent. A
    cached ``None`` is a hit."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"a cache holds at least one entry, not {capacity}")
        self.capacity = capacity
        self._entries: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K, default=None):
        """The cached value, or ``default`` on a miss."""
        value = self._entries.get(key, _MISSING)
        if value is _MISSING:
            return default
        self._entries.move_to_end(key)
        return value

    def put(self, key: K, value: V) -> V:
        """Cache ``value`` under ``key``; returns it."""
        self._entries[key] = value
        self._entries.move_to_end(key)
        if len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
        return value

    def get_or_compute(self, key: K, compute: Callable[[K], V]) -> V:
        """The cached value, else ``compute(key)``, cached."""
        value = self._entries.get(key, _MISSING)
        if value is not _MISSING:
            self._entries.move_to_end(key)
            return value
        return self.put(key, compute(key))

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)
