"""Flags and checks several draft commands share."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from sealed.infrastructure.resume import ResumableFlags, Resumed, ResumeRefused


def _add_card_embeddings_path(parser: argparse.ArgumentParser, *, resumable: bool = False) -> None:
    """Where the ``.npz`` card embeddings ``sealed encode-cards`` wrote are read."""
    parser.add_argument(
        "--card-embeddings-path", default=None,
        help=(
            "Directory of the .npz card embeddings, laid out like --cards-path "
            "(sealed encode-cards --card-embeddings-path); default: beside the cards "
            "in --cards-path." + (" Resumable." if resumable else "")
        ),
    )


def _add_checkpoint_dir(parser: argparse.ArgumentParser, *, help_text: str) -> None:
    parser.add_argument("--checkpoint-dir", default=None, help=help_text)


def _optional_path(value: str | None) -> Path | None:
    return Path(value) if value else None


def _picker_checkpoint_missing(args: argparse.Namespace) -> bool:
    """Print the error and return True when --build-method picker lacks --picker-checkpoint."""
    if args.build_method != "picker" or args.picker_checkpoint is not None:
        return False
    print("Error: --picker-checkpoint is required by --build-method picker.", file=sys.stderr)
    return True


#: The paths an offline trainer cannot start without: a fresh run gives them,
#: a resumed run inherits them from its checkpoint.
TRAINER_REQUIRED_PATHS: tuple[str, ...] = ("drafts_path", "cards_path", "checkpoint_dir")


def _load_agent_checkpoint(path: Path) -> Any:
    from draft.infrastructure.draft_agent_store import DraftAgentStore

    return DraftAgentStore().load_checkpoint(path)


def _resolve_resumable(
    args: argparse.Namespace, flags: ResumableFlags, config_cls: type,
) -> Resumed | None:
    """An offline trainer's resumable flags, resolved against ``--resume``'s
    checkpoint; None after printing the error when that checkpoint is missing
    or lacks an entry the run needs, or when a required path is not given."""
    try:
        return flags.resolve(args, config_cls, _load_agent_checkpoint)
    except ResumeRefused as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return None
