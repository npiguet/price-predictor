"""Flags and path readings several sealed commands share."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sealed.infrastructure.card_files import ConvertedCards


def _add_cards_path(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cards-path", required=True,
        help="Directory with the converted cards and, beside them, their card embeddings.",
    )


def _add_card_embeddings_path(parser: argparse.ArgumentParser, *, resumable: bool = False) -> None:
    """Where a reader finds the ``.npz`` card embeddings ``encode-cards`` wrote."""
    parser.add_argument(
        "--card-embeddings-path", default=None,
        help=(
            "Directory of the .npz card embeddings, laid out like --cards-path "
            "(encode-cards --card-embeddings-path); default: beside the cards in "
            "--cards-path." + (" Resumable." if resumable else "")
        ),
    )


def _card_embeddings_path(args: argparse.Namespace) -> Path | None:
    """``--card-embeddings-path``, None when unset (the embeddings beside the cards)."""
    return Path(args.card_embeddings_path) if args.card_embeddings_path else None


def converted_cards(args: argparse.Namespace) -> ConvertedCards:
    """The converted cards ``--cards-path`` names, with their embeddings in
    ``--card-embeddings-path``, or beside them when that is unset."""
    from sealed.infrastructure.card_files import ConvertedCards

    return ConvertedCards(
        Path(args.cards_path), card_embeddings_path=_card_embeddings_path(args),
    )
