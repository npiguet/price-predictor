"""Shares counted trial by trial, and their percentage as report text."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Rate:
    """``hits`` out of ``total`` trials."""

    hits: int = 0
    total: int = 0

    def add(self, hits: int | bool = 1, trials: int = 1) -> None:
        """Count ``trials`` more trials, ``hits`` of them hits (one trial by default,
        so ``add(won)`` counts a hit or a miss)."""
        self.hits += hits
        self.total += trials

    def __add__(self, other: Rate) -> Rate:
        return Rate(self.hits + other.hits, self.total + other.total)

    def pct(self) -> float:
        """``100 · hits / total``; 0 before any trial."""
        return 100 * self.hits / self.total if self.total else 0

    def percent(self, spec: str = ".1f", *, sign: str = "%", missing: str = "-") -> str:
        """:meth:`pct` formatted by ``spec`` and followed by ``sign``; ``missing``
        before any trial."""
        if not self.total:
            return missing
        return f"{self.pct():{spec}}{sign}"
