"""Write ``src/effects/domain/output_vocabularies.py``: the head's closed output lists.

Root spec section 11.2 and section 11.3 draw ``subtypes_gained``/``subtypes_lost``,
the created-objects groups' subtypes and ``keywords_gained``/``keywords_lost`` over
closed lists (FR-052, FR-053). Any subtype and any keyword can be gained or removed
(Blood Moon makes lands Mountains, a Treasure is a subtype, a card can give a creature
any keyword), so the lists are the full lists Forge knows, not the names a corpus
happened to show:

- ``SUBTYPES_CHANGED``: every subtype of ``forge-gui/res/lists/TypeLists.txt``, every
  section, in Forge's order (:func:`scan_forge_vocabularies.subtypes`, the reader the
  input's subtype list uses).
- ``KEYWORDS_CHANGED``: the overlay keywords first, in their order, then every keyword of
  ``forge.game.keyword.Keyword`` alphabetically, each in
  ``effects.domain.keyword_names.normalize_keyword``'s spelling. The enum is the table
  ``extract-keyword-definitions`` writes, read without a build or an ``output/`` file.

A checkpoint records the lists it trained on and a loader refuses another, so
rewriting the module means retraining. Rerun the script after a Forge move that adds a
type or a keyword; its test fails while the module differs from a fresh scan.

Usage: python scripts/scan_output_vocabularies.py [--forge DIR] [--output FILE]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from _lib.paths import REPO
from scan_forge_vocabularies import FORGE, TYPE_LISTS, subtypes

from effects.domain.effect_head_layout import OVERLAY_KEYWORDS
from effects.domain.keyword_names import normalize_keyword
from effects.domain.output_list_survey import ordered_keywords

OUTPUT = REPO / "src" / "effects" / "domain" / "output_vocabularies.py"
KEYWORD_ENUM = Path("forge-game/src/main/java/forge/game/keyword/Keyword.java")

_ENUM_KEYWORD = re.compile(r'^\s+[A-Z][A-Z0-9_]*\("([^"]*)",', re.M)


def forge_keywords(keyword_enum: str) -> frozenset[str]:
    """Every keyword of ``Keyword.java``'s enum, its display name in
    :func:`normalize_keyword`'s spelling; ``UNDEFINED`` (no name) is none."""
    names = _ENUM_KEYWORD.findall(keyword_enum)
    return frozenset(normalize_keyword(name) for name in names if name)


def scan(forge: Path) -> dict[str, tuple[str, ...]]:
    """The two closed lists, read from the Forge checkout at ``forge``."""
    type_lists = (forge / TYPE_LISTS).read_text(encoding="utf-8", errors="replace")
    keyword_enum = (forge / KEYWORD_ENUM).read_text(encoding="utf-8", errors="replace")
    return {
        "SUBTYPES_CHANGED": subtypes(type_lists),
        "KEYWORDS_CHANGED": ordered_keywords(forge_keywords(keyword_enum) | set(OVERLAY_KEYWORDS)),
    }


_COMMENTS = {
    "SUBTYPES_CHANGED": "Every subtype Forge knows, in ``TypeLists.txt`` order.",
    "KEYWORDS_CHANGED": "Every keyword Forge knows: overlay keywords first, then alphabetical.",
}


def render(lists: dict[str, tuple[str, ...]]) -> str:
    """The checked-in module's text."""
    lines = [
        "\"\"\"The head's closed output lists (FR-052, FR-053): generated, do not edit.",
        "",
        "Written by ``python scripts/scan_output_vocabularies.py`` from Forge: every subtype",
        "of ``TypeLists.txt`` and every keyword of ``Keyword.java``, since any of them can be",
        "gained or removed. A checkpoint records both lists and a loader refuses another, so",
        "rewriting this module means retraining; its test fails when the module differs from",
        "a fresh scan.",
        '"""',
    ]
    for name, values in lists.items():
        lines += ["", f"#: {_COMMENTS[name]}", f"{name}: tuple[str, ...] = ("]
        lines += [f"    {json.dumps(value, ensure_ascii=False)}," for value in values]
        lines.append(")")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--forge", type=Path, default=FORGE,
                        help="the Forge checkout to scan (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=OUTPUT,
                        help="the module to write (default: %(default)s)")
    args = parser.parse_args(argv)
    lists = scan(args.forge)
    args.output.write_text(render(lists), encoding="utf-8", newline="\n")
    print(", ".join(f"{len(values)} {name}" for name, values in lists.items())
          + f"; wrote {args.output}")


if __name__ == "__main__":
    main()
