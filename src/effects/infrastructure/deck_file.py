"""Writing a round's decks where the Forge worker can read them.

The generated-decks format (`LABEL;SET_CODE;Card1|...`) rather than a new one,
because `GeneratedDecksIndex` already parses it and the worker already knows how
to sample from it. What a coverage round needs beyond that is only that nothing
tries to resolve the set code — see the decks-only mode.

A steered altered-card round's deck (FR-058d) carries the rule the deck is
aimed at, the format's fourth column. The worker stamps every record of a game
``aimed_at`` with its two decks' rules. The line itself, rule column included,
is ``sealed.infrastructure.corpus_files``'s to write.
"""

from __future__ import annotations

from pathlib import Path

from sealed.infrastructure.corpus_files import GeneratedDecksWriter

#: Sentinel set code for decks drawn from the whole corpus rather than a set.
#: Never resolved against Forge's set table: the decks-only mode plays both
#: sides from the file and opens no pool.
COVERAGE_SET_CODE = "COVERAGE"


def write_deck_file(
    decks: list[list[str]], path: Path, *, label: str,
    rules: list[str | None] | None = None,
) -> int:
    """Write one deck per line under :data:`COVERAGE_SET_CODE`, replacing
    whatever was there. Returns the count.

    ``rules``, one per deck, gives each steered deck its rule column; a deck
    whose rule is None, and every deck without ``rules``, has none.

    Replacing rather than appending: a round's decks are built for that round's
    weights, and last round's decks would pull play back toward cards that have
    since been satisfied.
    """
    if rules is None:
        rules = [None] * len(decks)
    if len(rules) != len(decks):
        raise ValueError(f"{len(rules)} rules for {len(decks)} decks")
    with GeneratedDecksWriter(Path(path), label) as out:
        for deck, rule in zip(decks, rules, strict=True):
            out.write(COVERAGE_SET_CODE, deck, rule)
    return len(decks)
