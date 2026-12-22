"""The ``train-scorer`` command: its flags, the Phase A/B rules that refuse
a run, and the run the parser dispatches to, resume precedence included."""

from sealed.infrastructure.command_line._train_scorer._flags import RESUMABLE_FLAGS
from sealed.infrastructure.command_line._train_scorer._run import add_parser

__all__ = ["RESUMABLE_FLAGS", "add_parser"]
