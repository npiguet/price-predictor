"""The ``match-outcomes`` command: its flags, the checks that refuse a run
before any worker starts, and the supervisor run the parser dispatches to."""

from sealed.infrastructure.command_line._match_outcomes._flags import outcomes_dir
from sealed.infrastructure.command_line._match_outcomes._run import add_parser

__all__ = ["add_parser", "outcomes_dir"]
