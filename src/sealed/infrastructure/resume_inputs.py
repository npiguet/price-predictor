"""The paths a resumed trainer reads, for its run manifest: the flags given,
and for those not given the ones the resumed checkpoint recorded (the
precedence of :func:`sealed.infrastructure.cli_resume.resolve_resumable_args`)."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any


def recorded_training_config(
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


def inherited_paths(
    args: Namespace, names: Iterable[str], recorded: Mapping[str, Any] | None,
) -> list[str | Path]:
    """The paths a run reads under ``names``: each flag's value, else the resumed
    checkpoint's ``recorded`` one."""
    paths: list[str | Path] = []
    for name in names:
        value = getattr(args, name, None)
        if value is None and recorded is not None:
            value = recorded.get(name)
        if value is not None:
            paths.append(value)
    return paths
