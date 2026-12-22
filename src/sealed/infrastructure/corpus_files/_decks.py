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
from typing import TextIO, TypeVar

from price_predictor.infrastructure.append_only import count_complete_lines_and_truncate_partial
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


class GeneratedDecksWriter:
    """Writes a generated-decks file, one deck per line under one label, the
    inverse of :func:`read_generated_decks`.

    A fresh writer replaces the file. A resuming one keeps the file's complete
    lines, cuts off the partial line an interrupted run left at its end,
    counts the decks kept in ``already_written`` and appends. Each deck is on
    disk as soon as it is written, so an interrupted run keeps the decks built
    so far and ``tail -f`` on the file stays current.

    The file's directory is created and a resumed file is counted on
    construction; the file is open inside the ``with`` block. A label the
    line cannot hold (see :func:`deck_label`) raises ``ValueError``.
    """

    def __init__(self, path: Path, label: str, *, resume: bool = False) -> None:
        refusal = _label_refusal(label)
        if refusal is not None:
            raise ValueError(refusal)
        path.parent.mkdir(parents=True, exist_ok=True)
        #: The file written, and the deck label every line carries.
        self.path = path
        self.label = label
        self._mode = "a" if resume else "w"
        #: The decks a resumed file already held; 0 for a fresh one.
        self.already_written = count_complete_lines_and_truncate_partial(path) if resume else 0
        self._out: TextIO | None = None

    def __enter__(self) -> GeneratedDecksWriter:
        # buffering=1 is line buffering: every deck's newline flushes it to disk.
        self._out = open(self.path, self._mode, buffering=1, encoding="utf-8")
        return self

    def __exit__(self, *_exc: object) -> None:
        assert self._out is not None
        self._out.close()

    def write(self, set_code: str, cards: Sequence[str], rule: str | None = None) -> None:
        """Append one deck: ``LABEL;SET_CODE;Card1|...|CardN``, with ``rule``
        (the rule a steered deck is aimed at) as a fourth column when given."""
        assert self._out is not None
        line = f"{self.label};{set_code};{'|'.join(cards)}"
        self._out.write(f"{line};{rule}\n" if rule else f"{line}\n")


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
