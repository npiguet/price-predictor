"""The sealed commands as a test runs them, through ``command_line``'s parser."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from sealed.infrastructure.command_line import build_parser


def handler(command: str) -> Callable[[argparse.Namespace], int]:
    """The function ``python -m sealed <command>`` dispatches to, read off the
    parser when called: ``handler("build-decks")(args)`` runs the command over
    ``args``, parsed or built by the test, without its run manifest."""
    subcommands = next(
        action for action in build_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    return subcommands.choices[command].get_default("func")


def run_command(*argv: str) -> int:
    """Run ``python -m sealed argv`` in process, without its run manifest: the
    command's exit code."""
    args = build_parser().parse_args(argv)
    return args.func(args)
