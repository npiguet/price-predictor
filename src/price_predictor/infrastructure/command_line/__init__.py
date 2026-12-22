"""The commands of ``python -m price_predictor``: their parsers, handlers and run manifests.

Hides every handler, the flags' default paths and which directory each command
keeps its ``run.json`` in.
"""

from price_predictor.infrastructure.command_line._main import RUN_MANIFESTS, build_parser, main

__all__ = ["RUN_MANIFESTS", "build_parser", "main"]
