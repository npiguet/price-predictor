"""Resuming a trainer from its checkpoint.

Hides which value a resumable flag takes (**explicit CLI value > resumed
checkpoint's ``training_config`` value > dataclass default**, FR-010,
contracts/checkpoint-format.md §Resume Precedence), how a trainer's config is
recorded as that ``training_config`` and read back, the entries a resumed run
must find in it, which paths a run cannot start without, and the order those
refusals are made in. Every resumable trainer (``train-scorer``,
``train-picker``, the offline draft trainers) registers its resumable flags with
``default=None`` (a sentinel) and resolves them here, so the trainers cannot
drift.

A checkpoint is read through the trainer's own loader: any callable taking the
``--resume`` path and returning an object whose ``training_config`` is the
recorded config.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

from price_predictor.domain.dataclass_defaults import field_default

__all__ = [
    "ResumableFlags", "ResumeRefused", "Resumed", "recorded_config", "resumed_input_paths",
]

C = TypeVar("C")

#: The ``training_config`` entries every resumed trainer reads, so that a resumed
#: run never falls back to the default validation set or to the card
#: embeddings beside the cards.
_RESUMED_ENTRIES: tuple[str, ...] = ("validation_fraction", "card_embeddings_path")


class ResumeRefused(Exception):
    """A trainer cannot start from the flags it was given: its ``--resume``
    checkpoint is missing or lacks an entry the run reads, or a path the run
    needs was neither given nor recorded. The message names the checkpoint and
    entry, or the flags."""


def recorded_config(config: Any) -> dict[str, Any]:
    """A trainer's config dataclass as its checkpoints record it, the
    ``training_config`` a resumed run reads its flags from: every field, a
    ``Path`` as its string."""
    return {
        name: str(value) if isinstance(value, Path) else value
        for name, value in asdict(config).items()
    }


def _dataclass_default(config_cls: type, field_name: str) -> Any:
    """A dataclass field's default value: ``default``, then ``default_factory``,
    else ``None`` for a required field."""
    return field_default(config_cls.__dataclass_fields__[field_name], otherwise=None)


@dataclass(frozen=True)
class Resumed(Generic[C]):
    """What a trainer starts from, once its flags are resolved."""

    #: Every resumable flag's value, ready for ``config_cls(**values)``.
    values: dict[str, Any]
    #: What the trainer's loader returned for ``--resume``; None without it.
    checkpoint: C | None = None

    def recorded(self, name: str) -> Any:
        """What the resumed run recorded under ``name``, for a flag the
        trainer resolves itself; None without ``--resume`` or when the run
        recorded nothing there."""
        if self.checkpoint is None:
            return None
        return self.checkpoint.training_config.get(name)  # type: ignore[attr-defined]


@dataclass(frozen=True)
class ResumableFlags:
    """A trainer's resumable flags, each named for a field of its config
    dataclass: which of them hold paths, which paths a run cannot start
    without, and the ``training_config`` entries its resumed checkpoint must
    hold beyond the ones every trainer reads."""

    names: tuple[str, ...]
    paths: frozenset[str] = field(kw_only=True)
    required_paths: tuple[str, ...] = field(kw_only=True)
    required_entries: tuple[str, ...] = field(default=(), kw_only=True)

    def resolve(
        self, args: Namespace, config_cls: type, load: Callable[[Path], C],
    ) -> Resumed[C]:
        """Every resumable flag's value for the run ``args`` asks for.

        For each flag the value is the first of: the explicit CLI value
        (non-None), the value the ``--resume`` checkpoint recorded (non-None),
        or the default of ``config_cls``'s field. A path flag's value is a
        ``Path`` (``None`` stays ``None``).

        Raises :class:`ResumeRefused`, in this order: when ``load`` finds no
        checkpoint at ``--resume`` or refuses it for a missing entry; when its
        recorded config lacks an entry a resumed run reads; when a required
        path is neither given nor recorded.
        """
        checkpoint = self._load_resumed(args, load)
        recorded: Mapping[str, Any] = {} if checkpoint is None else (
            checkpoint.training_config  # type: ignore[attr-defined]
        )
        self._require_paths(args, recorded)
        values = {
            name: self._resolve_one(name, args, config_cls, recorded) for name in self.names
        }
        return Resumed(values, checkpoint)

    def _load_resumed(self, args: Namespace, load: Callable[[Path], C]) -> C | None:
        """The ``--resume`` checkpoint, holding every entry a resumed run
        reads; None without ``--resume``."""
        if args.resume is None:
            return None
        from price_predictor.infrastructure.torch_checkpoint import (
            MissingCheckpointEntry,
            required_entry,
        )

        path = Path(args.resume)
        try:
            checkpoint = load(path)
            recorded = dict(checkpoint.training_config)  # type: ignore[attr-defined]
            for key in (*_RESUMED_ENTRIES, *self.required_entries):
                required_entry(recorded, key, path, "Train again instead of resuming it.")
        except (FileNotFoundError, MissingCheckpointEntry) as exc:
            raise ResumeRefused(str(exc)) from exc
        return checkpoint

    def _require_paths(self, args: Namespace, recorded: Mapping[str, Any]) -> None:
        missing = [
            "--" + name.replace("_", "-") for name in self.required_paths
            if getattr(args, name) is None and not recorded.get(name)
        ]
        if missing:
            raise ResumeRefused(
                f"{', '.join(missing)} required (a resumed run inherits them from "
                "its checkpoint)."
            )

    def _resolve_one(
        self, flag: str, args: Namespace, config_cls: type, recorded: Mapping[str, Any],
    ) -> Any:
        value = getattr(args, flag, None)
        if value is None:
            value = recorded.get(flag)
        if value is None:
            value = _dataclass_default(config_cls, flag)
        if value is not None and flag in self.paths:
            value = Path(value)
        return value


def _recorded_training_config(
    load: Callable[[Path], Any], resume: str | Path | None,
) -> Mapping[str, Any] | None:
    """The ``training_config`` of the checkpoint ``--resume`` names, read by
    ``load``, or None without ``--resume`` or where the checkpoint cannot be
    read: the trainer reports that itself."""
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
    ``load``."""
    recorded = _recorded_training_config(load, getattr(args, "resume", None))
    paths: list[str | Path] = []
    for name in names:
        value = getattr(args, name, None)
        if value is None and recorded is not None:
            value = recorded.get(name)
        if value is not None:
            paths.append(value)
    return paths
