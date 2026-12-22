"""The ``train-scorer`` command: its flags, the Phase A/B rules that refuse
a run, and the run the parser dispatches to, resume precedence included."""

from sealed.infrastructure.command_line._train_scorer._flags import load_checkpoint
from sealed.infrastructure.command_line._train_scorer._run import add_parser

__all__ = ["add_parser", "load_checkpoint"]
