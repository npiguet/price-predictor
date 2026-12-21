"""Resuming a trainer from its checkpoint.

Hides which value a resumable flag takes (**explicit CLI value > resumed
checkpoint's ``training_config`` value > dataclass default**, FR-010,
contracts/checkpoint-format.md §Resume Precedence), the ``training_config``
entries a resumed run must find, and how a resumed run's input paths are read
back from its checkpoint. Every resumable trainer (``train-scorer``,
``train-picker``, the offline draft trainers) registers its resumable flags with
``default=None`` (a sentinel) and resolves them here, so the trainers cannot
drift.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from price_predictor.domain.dataclass_defaults import field_default

__all__ = ["ResumableFlags", "resumed_input_paths"]

#: The ``training_config`` entries every resumed trainer reads, so that a resumed
#: run never falls back to the default validation set or to the card
#: embeddings beside the cards.
_RESUMED_ENTRIES: tuple[str, ...] = ("validation_fraction", "card_embeddings_path")


def _dataclass_default(config_cls: type, field_name: str) -> Any:
    """A dataclass field's default value: ``default``, then ``default_factory``,
    else ``None`` for a required field."""
    return field_default(config_cls.__dataclass_fields__[field_name], otherwise=None)


@dataclass(frozen=True)
class ResumableFlags:
    """A trainer's resumable flags, each named for a field of its config
    dataclass, which of them hold paths, and the ``training_config`` entries
    its resumed checkpoint must hold beyond the ones every trainer reads."""

    names: tuple[str, ...]
    path_fields: frozenset[str]
    required: tuple[str, ...] = ()

    def check_resumed(self, training_config: Mapping[str, Any], path: Path) -> None:
        """Raise :class:`MissingCheckpointEntry` naming the first entry the
        resumed checkpoint's ``training_config`` lacks, so the resumed run never
        falls back to a default."""
        from price_predictor.infrastructure.torch_checkpoint import required_entry

        remedy = "Train again instead of resuming it."
        for key in (*_RESUMED_ENTRIES, *self.required):
            required_entry(dict(training_config), key, path, remedy)

    def resolve(
        self, args: Namespace, *, config_cls: type, resumed_config: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Every resumable flag's value, path-typed ones as ``Path``.

        For each flag the value is the first of: the explicit CLI value (non-None),
        the resumed checkpoint's stored value (non-None), or the dataclass default.
        Values of ``path_fields`` are wrapped in ``Path`` (``None`` stays
        ``None``); other values pass through unchanged. The returned dict is ready
        to splat into ``config_cls(**resolved)`` alongside the non-resumable flags.
        """
        return {
            flag: self._resolve_one(flag, args, config_cls, resumed_config)
            for flag in self.names
        }

    def _resolve_one(
        self, flag: str, args: Namespace, config_cls: type,
        resumed_config: Mapping[str, Any] | None,
    ) -> Any:
        value = getattr(args, flag, None)
        if value is None and resumed_config is not None:
            value = resumed_config.get(flag)
        if value is None:
            value = _dataclass_default(config_cls, flag)
        if value is not None and flag in self.path_fields:
            value = Path(value)
        return value


def _recorded_training_config(
    load: Callable[[Path], Any], resume: str | Path | None,
) -> Mapping[str, Any] | None:
    """The ``training_config`` of the checkpoint ``--resume`` names, read by ``load``
    (a store's ``load_checkpoint``), or None without ``--resume`` or where the
    checkpoint cannot be read: the trainer reports that itself."""
    if resume is None:
        return None
    try:
        return load(Path(resume)).training_config
    except (OSError, ValueError, KeyError, RuntimeError):
        return None


def resumed_input_paths(
    args: Namespace, names: Iterable[str], load: Callable[[Path], Any],
) -> list[str | Path]:
    """The paths a run reads under ``names``, for its run manifest: each flag's
    value, else the one recorded by the checkpoint ``--resume`` names, read by
    ``load`` (a store's ``load_checkpoint``)."""
    recorded = _recorded_training_config(load, getattr(args, "resume", None))
    paths: list[str | Path] = []
    for name in names:
        value = getattr(args, name, None)
        if value is None and recorded is not None:
            value = recorded.get(name)
        if value is not None:
            paths.append(value)
    return paths
