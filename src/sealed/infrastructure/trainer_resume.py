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

A checkpoint is read through the trainer's own loader, given once with its
flags: any callable taking the ``--resume`` path and returning an object whose
``training_config`` is the recorded config. The same flags answer what a run
reads and where it writes, for its run manifest.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

from price_predictor.domain.dataclass_defaults import field_default

__all__ = ["ResumableFlags", "ResumeRefused", "Resumed", "recorded_config"]

C = TypeVar("C")

#: The ``training_config`` entries every resumed trainer reads, so that a resumed
#: run never falls back to the default validation set or to the card
#: embeddings beside the cards.
_RESUMED_ENTRIES: tuple[str, ...] = ("validation_fraction", "card_embeddings_path")

#: The path flag naming where a run writes: every trainer's run directory.
_CHECKPOINT_DIR = "checkpoint_dir"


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
class ResumableFlags(Generic[C]):
    """A trainer's resumable flags, each named for a field of its config
    dataclass: which of them hold paths, which paths a run cannot start
    without, the ``training_config`` entries its resumed checkpoint must
    hold beyond the ones every trainer reads, and the trainer's loader of a
    ``--resume`` checkpoint."""

    names: tuple[str, ...]
    paths: frozenset[str] = field(kw_only=True)
    required_paths: tuple[str, ...] = field(kw_only=True)
    required_entries: tuple[str, ...] = field(default=(), kw_only=True)
    load: Callable[[Path], C] = field(kw_only=True)

    def resolve(self, args: Namespace, config_cls: type) -> Resumed[C]:
        """Every resumable flag's value for the run ``args`` asks for.

        For each flag the value is the first of: the explicit CLI value
        (non-None), the value the ``--resume`` checkpoint recorded (non-None),
        or the default of ``config_cls``'s field. A path flag's value is a
        ``Path`` (``None`` stays ``None``).

        Raises :class:`ResumeRefused`, in this order: when the loader finds
        no checkpoint at ``--resume`` or refuses it for a missing entry; when
        its recorded config lacks an entry a resumed run reads; when a
        required path is neither given nor recorded.
        """
        checkpoint = self._load_resumed(args)
        recorded: Mapping[str, Any] = {} if checkpoint is None else (
            checkpoint.training_config  # type: ignore[attr-defined]
        )
        self._require_paths(args, recorded)
        values = {
            name: self._resolve_one(name, args, config_cls, recorded) for name in self.names
        }
        return Resumed(values, checkpoint)

    def input_paths(self, args: Namespace) -> list[str | Path]:
        """The paths the run reads, for its run manifest: every path flag but
        the checkpoint directory, in the flags' order, each as given, else as
        the ``--resume`` checkpoint recorded it. A checkpoint that cannot be
        read adds nothing: the trainer reports that itself."""
        recorded = self._recorded(args)
        names = (
            name for name in self.names if name in self.paths and name != _CHECKPOINT_DIR
        )
        values = (_given_or_recorded(args, name, recorded) for name in names)
        return [value for value in values if value is not None]

    def checkpoint_dir(self, args: Namespace) -> Path | None:
        """The directory the run writes its checkpoints to, as ``resolve``
        resolves it, for its run manifest: ``--checkpoint-dir``, else the one
        the ``--resume`` checkpoint recorded; None when neither names one,
        a run the trainer refuses."""
        value = _given_or_recorded(args, _CHECKPOINT_DIR, self._recorded(args))
        return None if value is None else Path(value)

    def _recorded(self, args: Namespace) -> Mapping[str, Any]:
        """The ``training_config`` of the checkpoint ``--resume`` names; empty
        without ``--resume`` or where the checkpoint cannot be read."""
        resume = getattr(args, "resume", None)
        if resume is None:
            return {}
        try:
            return self.load(Path(resume)).training_config  # type: ignore[attr-defined]
        except (OSError, ValueError, KeyError, RuntimeError):
            return {}

    def _load_resumed(self, args: Namespace) -> C | None:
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
            checkpoint = self.load(path)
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


def _given_or_recorded(args: Namespace, name: str, recorded: Mapping[str, Any]) -> Any:
    """The flag's value, else the one a resumed checkpoint recorded."""
    value = getattr(args, name, None)
    return recorded.get(name) if value is None else value
