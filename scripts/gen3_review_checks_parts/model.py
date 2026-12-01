"""What every check shares: the report line and the tally base class. The checks read a
record through ``_lib.raw_records``, the lenient reads."""

from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple


class Line(NamedTuple):
    """One report line: a check's name, the records it flagged and the records it looked at."""

    name: str
    count: int
    total: int


class Check:
    """A check is fed every record in shard order and reports its lines at the end."""

    def feed(self, record: dict) -> None:
        raise NotImplementedError

    def lines(self) -> list[Line]:
        raise NotImplementedError


class TallyCheck(Check):
    """A check that keeps a flagged/looked-at pair per name; ``NAMES`` always report."""

    NAMES: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.pairs: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for name in self.NAMES:
            self.pairs[name] = [0, 0]

    def add(self, name: str, flagged: bool) -> None:
        pair = self.pairs[name]
        pair[0] += int(flagged)
        pair[1] += 1

    def lines(self) -> list[Line]:
        return [Line(name, pair[0], pair[1]) for name, pair in sorted(self.pairs.items())]
