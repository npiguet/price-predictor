"""Pool and generated-deck files, read and written.

Pool files (written by ``generate-pools``, read by ``build-decks``) hold one
random sealed pool per line in the format ``SET_CODE;Card1|Card2|...|CardN``.

Generated-deck files (written by ``build-decks`` and ``pick-decks``, read by
``match-outcomes`` self-play) hold one finished 40-card deck per line in the
format ``LABEL;SET_CODE;Card1|Card2|...|Card40``, where ``LABEL`` is the deck
label passed to ``--label``. A steered altered-card round's deck (written by
the ``effects`` collectors) adds a fourth column, the rule the deck is aimed
at: ``LABEL;SET_CODE;Card1|...|Card40;RULE``. A card name never holds ``;``, so
the column cannot be read as part of the card list.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from itertools import islice
from pathlib import Path
from typing import TypeVar

from sealed.domain.deck import Deck, GeneratedDeck, SealedPool
from sealed.infrastructure.corpus_files._grammar import SEPARATORS, parse_pipe_list

_Row = TypeVar("_Row")


def _parse_head(path: Path, parse: Callable[[str], _Row], limit: int | None) -> list[_Row]:
    """``parse`` of each of the first ``limit`` (all when None) non-blank lines of
    ``path``, stripped, read lazily: a corpus runs to hundreds of MB and some
    callers want a head."""
    with path.open(encoding="utf-8") as handle:
        return [parse(line) for line in islice(filter(None, map(str.strip, handle)), limit)]


def read_pools(pools_file: Path, limit: int | None = None) -> list[SealedPool]:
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

    The inverse of :func:`read_generated_decks`'s per-line parse. Returned
    without a trailing newline — the caller adds the line terminator. Kept
    beside the parser so the read and write sides of the format cannot drift.
    """
    return f"{label};{set_code};{'|'.join(cards)}"


def read_generated_decks(decks_file: Path, limit: int | None = None) -> list[GeneratedDeck]:
    """Every deck of a generated-decks file, one
    ``LABEL;SET_CODE;Card1|...|Card40[;RULE]`` per non-blank line, or its first
    ``limit`` decks. ``ValueError`` names a line missing the label or set-code
    separator.
    """
    return _parse_head(decks_file, _parse_generated_deck, limit)


def _parse_generated_deck(line: str) -> GeneratedDeck:
    """One line, split into at most four fields as the connector's
    ``GeneratedDecksIndex`` splits it; an empty fourth field is no rule."""
    fields = line.split(";", 3)
    if len(fields) < 3:
        raise ValueError(
            f"Generated-decks line missing label/set-code separators: {line!r}"
        )
    label, set_code, names_field = fields[:3]
    rule = fields[3].strip() if len(fields) == 4 else ""
    return GeneratedDeck(label, set_code, Deck.of(parse_pipe_list(names_field)), rule or None)


def _label_refusal(value: str) -> str | None:
    """Why ``value`` cannot be a deck label, or None."""
    if not value:
        return "--label must be a non-empty string"
    if any(ch in SEPARATORS for ch in value):
        return (
            f"--label must not contain ';' or '|' (file-format separators), "
            f"got: {value!r}"
        )
    if any(ch.isspace() for ch in value):
        return f"--label must not contain whitespace, got: {value!r}"
    return None


def deck_label(value: str) -> str:
    """``--label``'s argparse type: a deck label the generated-decks line can
    hold, a non-empty string with no ';', '|', or whitespace."""
    refusal = _label_refusal(value)
    if refusal is not None:
        raise argparse.ArgumentTypeError(refusal)
    return value
