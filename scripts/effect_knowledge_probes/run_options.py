"""A probing run's command line, read once into a frozen object (``run.parse_args``).

The stages of a run (``probing``, ``probe_stages``, ``freeze_run``,
``method_c_probe``) read what they need from it by name; a flag that skips a stage
on the command line (``--no-sweeps``) is the stage's positive switch here
(``sweeps``).

Nothing here does work at import time.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MethodC:
    """Method C's shallow trunk: its layers (0 or 1) and its optimiser steps."""

    layers: int
    steps: int


@dataclass(frozen=True)
class ProbeRunOptions:
    """Everything one probing run, or one freeze of a selection set, was asked for."""

    checkpoint: Path | None
    corpus: Path | None
    cards_folders: tuple[Path, ...] | None
    abilities_root: Path | None
    vocab_path: Path | None
    keyword_definitions: Path | None
    freeze_probe_set: bool
    families: tuple[str, ...] | None
    half: str
    per_layer: bool
    #: None unless ``--method-c``.
    method_c: MethodC | None
    sweeps: bool
    ablation: bool
    board: bool
    gen3_probes: bool
    reports_dir: Path
    output: Path | None
    probe_set_dir: Path | None
    probe_records: int
    probe_per_game: int
    profile_shards: int
    ablation_records: int
    board_records: int | None
    board_shards: int | None

    @classmethod
    def of(cls, args: argparse.Namespace) -> ProbeRunOptions:
        """The options a parsed command line states, the skip flags made positive."""
        method_c = MethodC(args.method_c_layers, args.method_c_steps) if args.method_c else None
        return cls(
            checkpoint=args.checkpoint, corpus=args.corpus,
            cards_folders=tuple(args.cards_folder) if args.cards_folder else None,
            abilities_root=args.abilities_root, vocab_path=args.vocab_path,
            keyword_definitions=args.keyword_definitions,
            freeze_probe_set=args.freeze_probe_set,
            families=tuple(args.families) if args.families else None,
            half=args.half, per_layer=args.per_layer, method_c=method_c,
            sweeps=not args.no_sweeps, ablation=not args.no_ablation, board=not args.no_board,
            gen3_probes=not args.no_gen3_probes, reports_dir=args.reports_dir,
            output=args.output, probe_set_dir=args.probe_set_dir,
            probe_records=args.probe_records, probe_per_game=args.probe_per_game,
            profile_shards=args.profile_shards, ablation_records=args.ablation_records,
            board_records=args.board_records, board_shards=args.board_shards,
        )

    @property
    def selection_dir(self) -> Path:
        """Where the selection set is frozen and read: ``--probe-set-dir``, else
        ``--reports-dir``."""
        return self.probe_set_dir or self.reports_dir
