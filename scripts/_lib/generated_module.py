"""The skeleton every ``scan_*`` script writes a generated module of ``src/`` with: a
docstring saying who wrote it, then named tuples of literals, one per scanned list."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from _lib.paths import FORGE_RES

#: The sibling Forge checkout every scan reads by default.
FORGE = FORGE_RES.parents[1]


@dataclass(frozen=True)
class TupleConstant:
    """One module-level tuple: ``NAME: annotation = (item, ...)``, each item on its
    own line with its note as a trailing comment, under a ``#:`` comment when given."""

    name: str
    annotation: str
    items: Sequence[str]
    comment: str | None = None
    notes: Sequence[str] = ()

    def lines(self) -> list[str]:
        lines = [""]
        if self.comment is not None:
            lines.append(f"#: {self.comment}")
        lines.append(f"{self.name}: {self.annotation} = (")
        notes = self.notes or [None] * len(self.items)
        lines += [f"    {item}," + (f"  # {note}" if note else "")
                  for item, note in zip(self.items, notes, strict=True)]
        lines.append(")")
        return lines


def render_module(docstring: str, constants: Iterable[TupleConstant]) -> str:
    """The module's text: ``docstring`` between triple quotes, then each constant."""
    lines = [f'"""{docstring}', '"""']
    for constant in constants:
        lines += constant.lines()
    return "\n".join(lines) + "\n"


def scan_parser(doc: str, output: Path) -> argparse.ArgumentParser:
    """A scan script's ``--forge`` and ``--output`` (default: the module it owns);
    its description is the first paragraph of ``doc``."""
    parser = argparse.ArgumentParser(description=doc.split("\n\n")[0])
    parser.add_argument("--forge", type=Path, default=FORGE,
                        help="the Forge checkout to scan (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=output,
                        help="the module to write (default: %(default)s)")
    return parser


def write_module(path: Path, text: str) -> None:
    """Write ``text`` with LF line ends on every platform."""
    path.write_text(text, encoding="utf-8", newline="\n")
