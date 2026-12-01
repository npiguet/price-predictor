"""Parse sealed pool and generated-deck files.

Pool files (input to ``build-decks``) hold one random booster pool per line
in the format ``SET_CODE;Card1|Card2|...|CardN``.

Generated-deck files (output of ``build-decks``, input to ``match-outcomes``
self-play) hold one finished 40-card deck per line in the format
``LABEL;SET_CODE;Card1|Card2|...|Card40``, where ``LABEL`` is the
generation-method tag passed to ``build-decks --label``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TypeVar

from price_predictor.infrastructure.append_only import (
    count_complete_lines_and_truncate_partial as _count_and_truncate,
)
from sealed.domain.deck import Deck
from sealed.infrastructure.delimited import parse_pipe_list

_Row = TypeVar("_Row")


@dataclass(frozen=True, slots=True)
class SealedPool:
    """One line of a pools file: a set code and the booster pool's card names."""

    set_code: str
    cards: list[str]


@dataclass(frozen=True, slots=True)
class GeneratedDeck:
    """One line of a generated-decks file: a labelled, set-stamped ``Deck``.

    ``label`` is the generation-method tag (e.g. ``"gen-2"``,
    ``"gen-3-experimental"``) recorded by ``build-decks --label`` and used
    by ``match-outcomes`` as the ``method_A`` / ``method_B`` value when this
    deck is sampled into a self-play match.
    """

    label: str
    set_code: str
    deck: Deck

    @property
    def cards(self) -> tuple[str, ...]:
        return self.deck.cards


def _parse_head(path: Path, parse: Callable[[str], _Row], limit: int | None) -> list[_Row]:
    """``parse`` of each of the first ``limit`` (all when None) non-blank lines of
    ``path``, stripped, read lazily: a corpus runs to hundreds of MB and some
    callers want a head."""
    with path.open(encoding="utf-8") as handle:
        return [parse(line) for line in islice(filter(None, map(str.strip, handle)), limit)]


def parse_pools(pools_file: Path, limit: int | None = None) -> list[SealedPool]:
    """The pools of a pools.txt file (``SET_CODE;Card1|...|CardN`` per line,
    blank lines ignored), in file order; only the first ``limit`` when given,
    the rest of the file unread. A line without ``;`` raises ``ValueError``.
    """
    return _parse_head(pools_file, _parse_pool, limit)


def _parse_pool(line: str) -> SealedPool:
    if ";" not in line:
        raise ValueError(f"Pool line missing ';' set code separator: {line!r}")
    set_code, _, names_field = line.partition(";")
    return SealedPool(set_code, parse_pipe_list(names_field))


def format_generated_deck(label: str, set_code: str, cards: Sequence[str]) -> str:
    """Render one generated-decks line: ``LABEL;SET_CODE;Card1|...|CardN``.

    The inverse of :func:`parse_generated_decks`'s per-line parse. Returned
    without a trailing newline — the caller adds the line terminator. Kept
    beside the parser so the read and write sides of the format cannot drift.
    """
    return f"{label};{set_code};{'|'.join(cards)}"


def count_complete_lines_and_truncate_partial(path: Path) -> int:
    """Count newline-terminated lines in ``path`` and prepare it for append.

    Shared by ``build-decks --resume`` and ``pick-decks --resume``, which both
    append one ``format_generated_deck`` line per pool and need identical
    append-and-skip recovery semantics. The rule itself is the repo-wide one in
    ``price_predictor.infrastructure.append_only``; this name is kept because
    both resume paths already import it from here.
    """
    return _count_and_truncate(path)


def parse_generated_decks(decks_file: Path, limit: int | None = None) -> list[GeneratedDeck]:
    """Every deck of a generated-decks file, one ``LABEL;SET_CODE;Card1|...|Card40``
    per non-blank line, or its first ``limit`` decks. ``ValueError`` names a line
    missing the label or set-code separator.
    """
    return _parse_head(decks_file, _parse_generated_deck, limit)


def _parse_generated_deck(line: str) -> GeneratedDeck:
    parts = line.split(";", 2)
    if len(parts) < 3:
        raise ValueError(
            f"Generated-decks line missing label/set-code separators: {line!r}"
        )
    label, set_code, names_field = parts
    return GeneratedDeck(label=label, set_code=set_code, deck=Deck.of(parse_pipe_list(names_field)))
