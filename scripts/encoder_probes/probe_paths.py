"""Where the encoder probes read their inputs and write their artifacts.

Every location comes from the command line: ``add_join_arguments`` and
``add_encoder_arguments`` declare the input flags, ``--out-dir`` the run
directory, and ``EncoderPaths.from_args`` gathers them once. One battery is one
run: the intermediates a script leaves for later ones (the join table, the card
table, the fitted probes, the corpus matrix, the caches) sit in ``--out-dir``.
Importing this module reads and creates nothing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


def add_cards_arguments(parser: argparse.ArgumentParser) -> None:
    """The converted cards (with their ``.npz`` embeddings) and the label file."""
    parser.add_argument("--cards-path", type=Path, required=True,
                        help="Converted cards, each .txt with its cached .npz embedding beside it.")
    parser.add_argument("--winnability-labels", type=Path, required=True,
                        help="winnability-labels.txt, the winnability labels.")


def add_join_arguments(parser: argparse.ArgumentParser) -> None:
    """Every input the join table is built from."""
    add_cards_arguments(parser)
    parser.add_argument("--forge-hints", type=Path, required=True,
                        help="forge_hints.csv from scorer_probes/forge_hints.py "
                             "(a missing file leaves the Forge columns out).")
    parser.add_argument("--all-printings", type=Path, required=True,
                        help="MTGJSON AllPrintings.json, for the earliest printings "
                             "(a missing file leaves them out).")


def add_encoder_arguments(parser: argparse.ArgumentParser, *, checkpoint: bool = True) -> None:
    """The sealed encoder checkpoint and the vocabulary it tokenizes with."""
    if checkpoint:
        parser.add_argument("--encoder-checkpoint", type=Path, required=True,
                            help="The sealed encoder checkpoint probed.")
    parser.add_argument("--vocab-path", type=Path, required=True,
                        help="The vocab.txt the encoder was trained with.")


@dataclass(frozen=True)
class EncoderPaths:
    """The paths one probe script reads and writes: the join table's inputs,
    the encoder (when the script declares it) and the run directory."""

    out_dir: Path
    cards_path: Path
    winnability_labels: Path
    forge_hints: Path
    all_printings: Path
    encoder_checkpoint: Path | None = None
    vocab_path: Path | None = None

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> EncoderPaths:
        """The paths ``add_join_arguments``, ``add_encoder_arguments`` and
        ``--out-dir`` name, made absolute: the join table stores its card
        files' paths, which must not depend on the working directory."""
        def optional(name: str) -> Path | None:
            value = getattr(args, name, None)
            return None if value is None else value.resolve()

        return cls(
            out_dir=args.out_dir.resolve(), cards_path=args.cards_path.resolve(),
            winnability_labels=args.winnability_labels.resolve(),
            forge_hints=args.forge_hints.resolve(),
            all_printings=args.all_printings.resolve(),
            encoder_checkpoint=optional("encoder_checkpoint"),
            vocab_path=optional("vocab_path"),
        )

    def encoder(self) -> tuple[Path, Path]:
        """``(checkpoint, vocab)``; the script must declare ``add_encoder_arguments``."""
        if self.encoder_checkpoint is None or self.vocab_path is None:
            raise ValueError("this probe declares no --encoder-checkpoint / --vocab-path")
        return self.encoder_checkpoint, self.vocab_path

    @property
    def join_table(self) -> Path:
        """Written by ``build_join`` (``p0_build.py``)."""
        return self.out_dir / "join_table.pkl"

    @property
    def unjoined(self) -> Path:
        return self.out_dir / "unjoined.csv"

    @property
    def printings_cache(self) -> Path:
        return self.out_dir / "printings.pkl"

    @property
    def corpus_matrix(self) -> Path:
        return self.out_dir / "corpus_embeddings.npz"

    @property
    def subtype_cache(self) -> Path:
        return self.out_dir / "subtype_freq.pkl"

    @property
    def card_table(self) -> Path:
        """Written by ``p0b_card_table.py``."""
        return self.out_dir / "card_table.pkl"
