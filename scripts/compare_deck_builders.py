#!/usr/bin/env python
"""Build decks three ways on one shared set of pools, for side-by-side comparison.

Generates (or reuses) N sealed pools, then builds one 40-card deck per pool with
each of three methods:

  * ``forge-best``   - Forge's own optimal deckbuilder (``DeckBuilderMain``)
  * ``deck-builder`` - the ``sealed build-decks`` scorer-guided deck search
  * ``deck-picker``  - the ``sealed pick-decks`` deck picker

It writes one file per method, each in the ``sealed build-decks --print-decks``
human-readable format (``=== Deck N  score=... ===`` header + one card per line
with mana cost). Every deck's score header is rated by the *same* teacher
scorer, so the three files are directly comparable pool-by-pool: ``Deck N`` is
the same pool in all three files.

The decks come from the builders the two commands run (``Builder``), so they
match exactly what the commands would produce.

Example:
    python scripts/compare_deck_builders.py \
        --size 50 \
        --scorer-checkpoint models/sealed/scorer/gen-4/512-...mwlog.pt \
        --picker-checkpoint models/sealed/picker/best_20260521_071908.pt \
        --cards-path output/cardsfolder-512/ \
        --output-dir output/sealed/compare/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from price_predictor.infrastructure.run_manifest import ScriptRun, run_script
from price_predictor.infrastructure.torch_checkpoint import exit_2_on_missing_entry
from sealed.application.deck_building import Builder, format_decks_for_display, score_decks
from sealed.domain.deck import SealedPool
from sealed.domain.deck_search import NONLAND_DECK_SIZE, DeckSearchSettings
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.checkpoints import load_scorer
from sealed.infrastructure.corpus_files import read_pools
from sealed.infrastructure.forge_workers import PlaytestConnector


def _log(msg: str) -> None:
    print(msg, flush=True)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--size", type=int, default=50,
                    help="Number of sealed pools to generate (default: 50).")
    ap.add_argument("--set", dest="set_code", default=None,
                    help="Set code (e.g. BLB). Omit for a random sealed-legal "
                         "set per pool.")
    ap.add_argument("--scorer-checkpoint", required=True, type=Path,
                    help="Teacher scorer checkpoint. Builds the deck-builder "
                         "decks AND scores all three methods' decks.")
    ap.add_argument("--picker-checkpoint", required=True, type=Path,
                    help="Trained picker checkpoint for the deck-picker method.")
    ap.add_argument("--cards-path", type=Path, required=True,
                    help="Converted-card / stored card embeddings dir (must match the "
                         "encoder the scorer and picker were trained on).")
    ap.add_argument("--output-dir", type=Path, required=True,
                    help="Directory for the three output files (the run directory).")
    ap.add_argument("--pools-path", type=Path, default=None,
                    help="Reuse an existing pools.txt instead of generating "
                         "new pools (skips the Forge pool-generation step).")
    # build-decks search knobs; defaults mirror `sealed build-decks`.
    ap.add_argument("--sa-temperature", type=float, default=0.8,
                    help="deck-search initial temperature (0 = pure greedy).")
    ap.add_argument("--sa-cooling", type=float, default=0.85)
    ap.add_argument("--sa-max-iterations", type=int, default=200)
    return ap.parse_args(argv)


def _load_pools(args: argparse.Namespace) -> list[SealedPool]:
    if args.pools_path is not None:
        _log(f"Using existing pools: {args.pools_path}")
        return read_pools(args.pools_path)
    pools_dir = args.output_dir / "pools"
    _log(f"Generating {args.size} pools (set={args.set_code or 'random'})...")
    PlaytestConnector().generate_pools(args.set_code, args.size, pools_dir)
    return read_pools(pools_dir / "pools.txt")


def _log_progress(label: str, i: int, total: int, step: int) -> None:
    if i % step == 0 or i == total:
        _log(f"  {label} {i}/{total}")


def _build_decks(label: str, builder: Builder, pools: list[list[str]]) -> list[list[str]]:
    """The builder's deck for each of the buildable ``pools``, with a progress line now and then."""
    decks: list[list[str]] = []
    step = max(1, len(pools) // 20)
    for i, pool in enumerate(pools, 1):
        deck = builder.build(pool)
        assert deck is not None
        decks.append(deck)
        _log_progress(label, i, len(pools), step)
    return decks


def main(argv: list[str]) -> int:
    args = _parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return run_script(
        args.output_dir, lambda: _run(args),
        ScriptRun(
            script=__file__, argv=argv,
            inputs=[args.scorer_checkpoint, args.picker_checkpoint, args.cards_path,
                    args.pools_path],
        ),
    )


def _run(args: argparse.Namespace) -> int:
    _log(f"Output dir: {args.output_dir}")
    cards = ConvertedCards(args.cards_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_pools = _load_pools(args)
    # One teacher scorer instance both builds the deck-builder decks and scores
    # every method's decks, so the score headers are directly comparable.
    with exit_2_on_missing_entry():
        scorer = load_scorer(args.scorer_checkpoint, device)
        picker = Builder.picking(args.picker_checkpoint, cards)
    search = Builder.searching(scorer, cards, DeckSearchSettings(
        temperature=args.sa_temperature, cooling=args.sa_cooling,
        max_iterations=args.sa_max_iterations,
    ))

    # A builder skips a pool it cannot build from: leaving those out for every
    # method keeps the three files aligned (Deck N is the same pool in each).
    kept = [pool.cards for pool in raw_pools if search.can_build(pool.cards)]
    _log(f"{len(kept)} usable pools "
         f"({len(raw_pools) - len(kept)} skipped for <{NONLAND_DECK_SIZE} embeddable cards)")
    if not kept:
        _log("No usable pools; aborting.")
        return 1

    _log("Building forge-best decks (Forge JVM)...")
    forge_decks = PlaytestConnector().build_forge_best_decks(kept)

    _log("Building deck-builder (scorer deck search) decks...")
    search_decks = _build_decks("deck-builder", search, kept)

    _log("Building deck-picker decks...")
    picker_decks = _build_decks("deck-picker", picker, kept)

    _log("\nScoring all decks with the teacher scorer and writing files:")
    for name, decks in (
        ("forge-best", forge_decks),
        ("deck-builder", search_decks),
        ("deck-picker", picker_decks),
    ):
        scores = score_decks(scorer, decks, cards)
        out = args.output_dir / f"{name}.txt"
        out.write_text(
            format_decks_for_display(decks, cards, scores), encoding="utf-8",
        )
        mean = sum(scores) / len(scores) if scores else 0.0
        _log(f"  {name:<13} {len(decks):>4} decks  mean_score={mean:+.4f}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
