"""A run-long cache keeps at most its capacity, evicting the least recently used."""

from __future__ import annotations

import pytest

from effects.domain.bounded_cache import BoundedCache


def test_a_miss_computes_and_a_hit_reuses():
    calls = []
    cache = BoundedCache(3)

    def compute(key):
        calls.append(key)
        return key * 2

    assert cache.get_or_compute(2, compute) == 4
    assert cache.get_or_compute(2, compute) == 4
    assert calls == [2]


def test_the_least_recently_used_entry_goes_first():
    cache = BoundedCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # "a" is now the most recent
    cache.put("c", 3)
    assert "b" not in cache
    assert ("a" in cache, "c" in cache, len(cache)) == (True, True, 2)


def test_a_cached_none_is_a_hit_not_a_miss():
    calls = []
    cache = BoundedCache(2)
    assert cache.get_or_compute("k", lambda key: calls.append(key)) is None
    assert cache.get_or_compute("k", lambda key: calls.append(key)) is None
    assert calls == ["k"]


def test_get_returns_the_default_on_a_miss():
    assert BoundedCache(1).get("absent", "fallback") == "fallback"


def test_a_capacity_below_one_is_refused():
    with pytest.raises(ValueError):
        BoundedCache(0)
