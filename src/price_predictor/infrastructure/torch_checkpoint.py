"""Shared helpers for saving/loading torch checkpoint files with dataclass configs."""

from __future__ import annotations

import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar

import torch

from price_predictor.infrastructure.atomic_write import write_atomically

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
    safe_globals: list[type] | None = None,
) -> tuple[dict[str, Any], T]:
    """Load a checkpoint and return ``(payload_without_config, config)``.

    Handles both legacy checkpoints (config stored as a dataclass instance)
    and current ones (config stored as a dict via ``asdict``).
    """
    kwargs: dict[str, Any] = {"map_location": "cpu", "weights_only": weights_only}
    if weights_only and safe_globals:
        ctx = torch.serialization.safe_globals(safe_globals)
    else:
        ctx = None

    if ctx is not None:
        with ctx:
            raw = torch.load(path, **kwargs)
    else:
        raw = torch.load(path, **kwargs)

    raw_config = raw.pop("config")
    config = (
        raw_config
        if isinstance(raw_config, config_cls)
        else config_cls(**raw_config)
    )
    return raw, config
