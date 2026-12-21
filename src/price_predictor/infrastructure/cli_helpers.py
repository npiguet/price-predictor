"""Shared argparse helpers for registering dataclass-backed CLI flags."""

from __future__ import annotations

import argparse
import typing

from price_predictor.domain.dataclass_defaults import field_default


def add_dataclass_arg(
    parser: argparse.ArgumentParser,
    dataclass_cls: type,
    field_name: str,
    help_text: str,
) -> None:
    """Register an argparse option whose default is pulled from a dataclass field.

    The CLI flag is ``--{field_name.replace('_', '-')}``. Boolean fields become
    ``store_true`` flags and the dataclass default must be ``False``.
    """
    field = dataclass_cls.__dataclass_fields__[field_name]  # type: ignore[attr-defined]
    default = field_default(field)
    cli_flag = f"--{field_name.replace('_', '-')}"

    if field.type is bool or field.type == "bool":
        if default is not False:
            raise ValueError(
                f"store_true flag {cli_flag} needs dataclass default=False, "
                f"got {default!r}"
            )
        parser.add_argument(
            cli_flag, dest=field_name, action="store_true", help=help_text,
        )
        return

    arg_type = _infer_type(field.type)
    parser.add_argument(
        cli_flag,
        dest=field_name,
        type=arg_type,
        default=default,
        help=f"{help_text} (default: {default})",
    )


def _infer_type(annotation: typing.Any) -> typing.Callable:
    if annotation is int or annotation == "int":
        return int
    if annotation is float or annotation == "float":
        return float
    return str
