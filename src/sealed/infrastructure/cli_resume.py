"""Resume-precedence resolution shared by resumable training CLIs.

``train-scorer`` and ``train-picker`` both register their resumable flags with
``default=None`` (a sentinel) so a value can be resolved with the precedence
**explicit CLI value > resumed checkpoint's ``training_config`` value > dataclass
default** (FR-010, contracts/checkpoint-format.md §Resume Precedence). This
module holds that resolution so the two commands cannot drift.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from price_predictor.domain.dataclass_defaults import field_default


def dataclass_default(config_cls: type, field_name: str) -> Any:
    """Return a dataclass field's default value: ``default``, then
    ``default_factory``, else ``None`` for a required field."""
    return field_default(config_cls.__dataclass_fields__[field_name], otherwise=None)


@dataclass(frozen=True)
class ResumableFlags:
    """A trainer's resumable flags, each named for a field of its config
    dataclass, and which of them hold paths."""

    names: tuple[str, ...]
    path_fields: frozenset[str]


#: The ``training_config`` entries every resumed trainer reads, so that a resumed
#: run never falls back to the default validation set or to the card
#: embeddings beside the cards.
RESUMED_ENTRIES: tuple[str, ...] = ("validation_fraction", "card_embeddings_path")


def require_resumed_training_config(
    training_config: Mapping[str, Any], path: Path, keys: Iterable[str],
) -> None:
    """Raise :class:`MissingCheckpointEntry` naming the first of ``keys`` the
    resumed checkpoint's ``training_config`` lacks, so the resumed run never
    falls back to a default."""
    from price_predictor.infrastructure.torch_checkpoint import required_entry

    remedy = "Train again instead of resuming it."
    for key in keys:
        required_entry(dict(training_config), key, path, remedy)


def resolve_resumable_args(
    args: Namespace,
    flags: ResumableFlags,
    *,
    config_cls: type,
    resumed_config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Resolve every resumable flag and coerce path-typed values to ``Path``.

    For each flag the value is the first of: the explicit CLI value (non-None),
    the resumed checkpoint's stored value (non-None), or the dataclass default.
    Values for flags in ``flags.path_fields`` are wrapped in ``Path`` (``None`` stays
    ``None``); other values pass through unchanged. The returned dict is ready
    to splat into ``config_cls(**resolved)`` alongside the non-resumable flags.
    """
    resolved: dict[str, Any] = {}
    for flag in flags.names:
        cli_value = getattr(args, flag, None)
        if cli_value is not None:
            value = cli_value
        elif resumed_config is not None and resumed_config.get(flag) is not None:
            value = resumed_config[flag]
        else:
            value = dataclass_default(config_cls, flag)
        if value is not None and flag in flags.path_fields:
            value = Path(value)
        resolved[flag] = value
    return resolved
