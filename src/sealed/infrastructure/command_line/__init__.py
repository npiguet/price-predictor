"""``python -m sealed``: the composition root of the sealed pipeline.

Hides every command's flags, defaults and help text, the checks that refuse a
run before it starts and their exit codes, how a resumed trainer fills the
flags it was not given, which paths each command's ``run.json`` records, and
how the commands' use cases, stores and connectors are wired together. A
caller runs a command with ``main([...])``; ``build_parser`` is the parser
``main`` parses with, for a test or a tool that reads the flags or the help.
"""

from sealed.infrastructure.command_line._main import build_parser, main

__all__ = ["build_parser", "main"]
