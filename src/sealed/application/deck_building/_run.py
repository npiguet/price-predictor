"""One deck per pool of a pools file, written to a generated-decks file."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from sealed.application.deck_building._builder import Builder, describe_method
from sealed.domain.deck import SealedPool
from sealed.infrastructure.corpus_files import GeneratedDecksWriter


def generate_decks(
    builder: Builder, pools: Sequence[SealedPool], decks: GeneratedDecksWriter,
) -> list[list[str]]:
    """Build one deck from each of ``pools`` the builder can build from, write
    each through ``decks`` as soon as it is built, and return those this call
    built. A resumed file's decks stand for the first pools, which are skipped.
    """
    total = len(pools)
    skip = decks.already_written
    if skip > 0:
        _log(f"Resume: {skip} decks already in {decks.path}, skipping pools 1..{skip}.")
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


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)
