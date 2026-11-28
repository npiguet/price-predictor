"""The frozen selection set's file: written once, atomically, never replaced by another."""

from __future__ import annotations

import json
from pathlib import Path

from effects.domain.selection_set import SelectionSet, SelectionSetError
from price_predictor.infrastructure.atomic_write import write_atomically


def write_selection_set(path: Path, selection: SelectionSet) -> Path:
    """Write ``selection`` sealed, as indented JSON with sorted keys.

    A set already at ``path`` is never replaced by another: checkpoints were
    selected against it, so a different one is refused
    (:class:`SelectionSetError`) and the same one leaves the file as it is. The
    file is written beside ``path`` and moved onto it, so a kill or a replace
    refused (a file another process holds, on Windows) leaves no truncated set,
    and the refusal names ``path``.
    """
    sealed = selection if selection.digest else selection.sealed()
    path = Path(path)
    if path.exists():
        try:
            held = json.loads(path.read_text(encoding="utf-8")).get("digest")
        except (OSError, ValueError, AttributeError):
            held = None
        if held == sealed.digest:
            return path
        raise SelectionSetError(
            f"{path} already holds a selection set (digest {held}) other than the "
            f"one just frozen (digest {sealed.digest}). Checkpoints trained on this "
            "corpus were selected against the one on disk; delete it first to "
            "replace it."
        )
    write_atomically(path, lambda temporary: _write_json(temporary, sealed))
    return path


def _write_json(path: Path, selection: SelectionSet) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(selection.to_json(), handle, indent=1, sort_keys=True)
        handle.write("\n")
