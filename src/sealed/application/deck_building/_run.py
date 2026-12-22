"""One deck per pool of a pools file, written to a generated-decks file."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime

from sealed.application.deck_building._builder import Builder, describe_method
from sealed.domain.deck import GeneratedDeck, SealedPool
from sealed.infrastructure.corpus_files import GeneratedDecksWriter, read_generated_decks


def generate_decks(
    builder: Builder, pools: Sequence[SealedPool], decks: GeneratedDecksWriter,
) -> list[list[str]]:
    """Build one deck from each of ``pools`` the builder can build from, write
    each through ``decks`` as soon as it is built, and return those this call
    built. A resumed run continues after the pool its file's last deck came from;
    a file whose decks did not come from ``pools``, in their order, raises
    ``ValueError``.
    """
    total = len(pools)
    skip = _pools_already_done(pools, decks) if decks.already_written else 0
    if skip > 0:
        _log(
            f"Resume: {decks.already_written} decks already in {decks.path}, "
            f"skipping pools 1..{skip}."
        )
    _log(f"Building decks for {total} pools{describe_method(builder, decks.label)}...")

    built: list[list[str]] = []
    # About a hundred progress lines, counted over the whole pools file so a
    # resumed run logs at the pools a fresh one would.
    interval = max(1, total // 100)
    with decks:
        for i, pool in enumerate(pools[skip:], start=skip + 1):
            deck = builder.build(pool.cards)
            if deck is not None:
                decks.write(pool.set_code, deck)
                built.append(deck)
            if i % interval == 0 or i == total:
                _log(f"  {i}/{total} pools processed ({len(built)} decks written)")
    _log(f"Done: {len(built)} decks written to {decks.path}")
    return built


def _pools_already_done(pools: Sequence[SealedPool], decks: GeneratedDecksWriter) -> int:
    """How many of the first ``pools`` the resumed file's decks account for.

    A pool no deck could be built from left no line, so the lines are not
    counted: each deck is traced to the next pool that holds its cards. That
    finds the pool it was built from, since a pool holding all of a deck's
    cards could be built from and has a deck of its own.
    """
    done = 0
    for line, deck in enumerate(read_generated_decks(decks.path), start=1):
        later = range(done, len(pools))
        source = next((i for i in later if _holds(pools[i], deck)), None)
        if source is None:
            raise ValueError(
                f"--resume: line {line} of {decks.path} holds a deck built from no pool after "
                f"the first {done}: the file was built from other pools, or holds a deck twice."
            )
        done = source + 1
    return done


def _holds(pool: SealedPool, deck: GeneratedDeck) -> bool:
    """Whether ``pool`` has the deck's set and its cards, copies counted, basic lands aside."""
    return pool.set_code == deck.set_code and (
        Counter(deck.deck.nonbasic_cards()) <= Counter(pool.cards))


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)
