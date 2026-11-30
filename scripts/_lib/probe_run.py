"""Run a probe script inside its run directory's ``run.json`` (the artifact layout):
the directory is ``--out-dir``, and the inputs are every path the parsed arguments
hold."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

OUT_DIR = "out_dir"


def add_out_dir_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Run directory every output of this script is written to.")


def path_arguments(args: argparse.Namespace) -> Iterator[Path]:
    """Every path the arguments hold, single or inside lists and tuples, except
    ``--out-dir``."""
    for name, value in vars(args).items():
        if name != OUT_DIR:
            yield from _paths_in(value)


def _paths_in(value: object) -> Iterator[Path]:
    if isinstance(value, Path):
        yield value
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _paths_in(item)


def run_probe(args: argparse.Namespace, body: Callable[[], int | None], script: str) -> int | None:
    """``body`` recorded in ``args.out_dir``'s ``run.json``, with the script's
    command line and every path argument as its inputs."""
    from price_predictor.infrastructure.run_manifest import ScriptRun, run_script

    return run_script(
        getattr(args, OUT_DIR), body,
        ScriptRun(script=script, argv=sys.argv[1:], inputs=list(path_arguments(args))),
    )
