"""The ``train-picker`` command: its flags, the checks that refuse a run,
and the run the parser dispatches to, resume precedence included."""

from sealed.infrastructure.command_line._train_picker._flags import load_checkpoint
from sealed.infrastructure.command_line._train_picker._run import add_parser

__all__ = ["add_parser", "load_checkpoint"]
