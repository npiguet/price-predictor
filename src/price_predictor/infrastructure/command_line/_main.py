"""``python -m price_predictor``: its parser, its run-manifest table and the dispatch.

Each command's flags and handler are in the module named after it beside this
one; ``convert``, ``check-convert`` and ``vocabulary`` are in ``_corpus``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from price_predictor.infrastructure.command_line._corpus import (
    _check_report,
    _converted_root,
    add_corpus_commands,
)
from price_predictor.infrastructure.command_line._evaluate import add_evaluate
from price_predictor.infrastructure.command_line._predict import add_predict
from price_predictor.infrastructure.command_line._serve import add_serve
from price_predictor.infrastructure.command_line._train import add_train
from run_files.run_manifest import READ_ONLY, ManifestTable, Writes, dispatch, tag_subcommands


def main(argv: Sequence[str] | None = None) -> int | None:
    """Run the command ``argv`` names (the process's own by default), logging to
    stderr; its exit code."""
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    parser = build_parser()
    tag_subcommands(parser)
    args = parser.parse_args(argv)

    if not hasattr(args, "func"):
        parser.print_help()
        return 1

    return dispatch(args, RUN_MANIFESTS, module="price_predictor", argv=argv)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="price_predictor",
        description="MTG card price predictor",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    add_train(subparsers)
    add_predict(subparsers)
    add_evaluate(subparsers)
    add_serve(subparsers)
    add_corpus_commands(subparsers)
    return parser


# ── run manifests ─────────────────────────────────────────────────────


_DATASET_INPUTS = ("output_dir", "prices_path", "printings_path")

#: Each subcommand's run manifest (``.claude/skills/artifact-layout``): the
#: argument naming its output and the ones it reads.
RUN_MANIFESTS: ManifestTable = {
    "train sklearn": Writes("model_output", inputs=_DATASET_INPUTS),
    "train transformer": Writes("model_output", inputs=(*_DATASET_INPUTS, "vocab_path")),
    "predict sklearn": READ_ONLY,
    "predict transformer": READ_ONLY,
    "evaluate sklearn": Writes(
        "output_csv", file=True, inputs=("model_path", *_DATASET_INPUTS),
    ),
    "evaluate transformer": READ_ONLY,
    "serve": READ_ONLY,
    "vocabulary": Writes("output_dir", inputs=("cards_path", "printings_path")),
    "convert": Writes(_converted_root, inputs=("cards_path", "tokens_path")),
    # Its report lands in --report's directory, else in the converted tree it
    # checks, which it never creates.
    "check-convert": Writes(
        _check_report, file=True, create=lambda args: bool(args.report),
        inputs=("output_path", "cards_path"),
    ),
}
