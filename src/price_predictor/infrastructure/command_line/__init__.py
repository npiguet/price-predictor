"""The commands of ``python -m price_predictor``: their parsers, handlers and run manifests."""

from price_predictor.infrastructure.command_line._main import RUN_MANIFESTS, build_parser

__all__ = ["RUN_MANIFESTS", "build_parser"]
