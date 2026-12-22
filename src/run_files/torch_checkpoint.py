"""Shared helpers for saving/loading torch checkpoint files with dataclass configs."""

from __future__ import annotations

import pickle
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar

import torch

from run_files.atomic_write import write_atomically

__all__ = [
    "MissingCheckpointEntry",
    "copy_atomically",
    "exit_2_on_missing_entry",
    "load_checkpoint",
    "required_entry",
    "save_checkpoint",
    "write_atomically",
]

T = TypeVar("T")


class MissingCheckpointEntry(ValueError):
    """A checkpoint, or a file a trainer wrote beside one, lacks an entry
    its reader requires."""


def required_entry(payload: dict[str, Any], key: str, path: Path, remedy: str) -> Any:
    """``payload[key]``; raise :class:`MissingCheckpointEntry` naming the
    checkpoint, the entry and ``remedy`` when the checkpoint has none."""
    if key not in payload:
        raise MissingCheckpointEntry(f"Checkpoint {path} has no '{key}' entry. {remedy}")
    return payload[key]


@contextmanager
def exit_2_on_missing_entry() -> Iterator[None]:
    """Turn a :class:`MissingCheckpointEntry` raised inside the block into an
    ``Error: <message>`` line on stderr and exit status 2."""
    try:
        yield
    except MissingCheckpointEntry as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def copy_atomically(source: Path, target: Path) -> None:
    """Copy ``source`` to ``target`` through :func:`write_atomically`."""
    write_atomically(target, lambda temporary: shutil.copyfile(source, temporary))


def save_checkpoint(path: Path, payload: dict[str, Any], config: Any) -> None:
    """Write ``{**payload, "config": asdict(config)}`` via ``torch.save``,
    atomically."""
    write_atomically(
        path, lambda temporary: torch.save({**payload, "config": asdict(config)}, temporary),
    )


def load_checkpoint(
    path: Path,
    config_cls: type[T],
    *,
    weights_only: bool = True,
) -> tuple[dict[str, Any], T]:
    """Load a checkpoint and return ``(payload_without_config, config)``.

    The checkpoint stores its config as a dict (``asdict``, as
    :func:`save_checkpoint` writes it). A checkpoint holding anything else
    raises :class:`MissingCheckpointEntry`: one whose config is not a dict,
    and, under ``weights_only``, one holding an object a weights-only load
    refuses to unpickle.
    """
    try:
        raw = torch.load(path, map_location="cpu", weights_only=weights_only)
    except pickle.UnpicklingError as exc:
        reason = str(exc).splitlines()[0]
        raise MissingCheckpointEntry(
            f"Checkpoint {path} holds an object a weights-only load refuses "
            f"({reason}). Retrain the model to write a loadable checkpoint.",
        ) from exc
    raw_config = required_entry(
        raw, "config", path, "Retrain the model to write a loadable checkpoint.",
    )
    if not isinstance(raw_config, dict):
        raise MissingCheckpointEntry(
            f"Checkpoint {path} stores its 'config' entry as a "
            f"{type(raw_config).__name__}, not a dict of {config_cls.__name__} "
            "fields. Retrain the model to write a loadable checkpoint.",
        )
    del raw["config"]
    return raw, config_cls(**raw_config)
