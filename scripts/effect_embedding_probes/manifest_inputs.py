"""What a battery script lists in its report directory's ``run.json`` as read."""

from __future__ import annotations

import argparse
from pathlib import Path


def battery_inputs(
    args: argparse.Namespace, altered_card_scripts: Path | None = None,
) -> list[Path]:
    """What a battery script reads: the checkpoint and what it records (corpus,
    altered-card tree, converted trees, vocabulary, keyword table) unless a flag names
    it, and the cache."""
    from effects.infrastructure.recorded_inputs import CheckpointFlags, checkpoint_reads

    return [
        *checkpoint_reads(args.checkpoint, CheckpointFlags(
            cards_folders=args.cards_folders, altered_card_scripts=altered_card_scripts,
        )),
        args.abilities_root,
    ]
