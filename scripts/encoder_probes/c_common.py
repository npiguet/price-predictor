"""Converted-card text surgery for the counterfactual probes.

Read and rewrite the fields of a converted card (``mana cost:``, ``types:``,
``power toughness:``, ability lines), plus the keyword and tribe vocabularies
the C battery substitutes. Every edit works on the non-blank lines of a
name-stripped text and re-joins them with ``\\n``, so a line index from
:func:`lines` addresses the same line in every helper.

Design rule inherited from R1/R2: positional placebos are large and negatively
biased, token substitutions are clean. So every contrast is built as a
*paired same-card difference between two arms with identical layout*.

:class:`CardCorpus` holds the per-card fields the battery picks its base cards
on, among them each card's :class:`CardClass`, and :func:`sample_rows` caps a
pick at a seeded random subset.
"""

from __future__ import annotations

import functools
import re
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _domain.card import ABILITY_PREFIXES, Card, Line, subtypes  # noqa: E402
from probe_vocabulary import KW_COL  # noqa: E402

from price_predictor.domain.value_objects import mana_cost_symbols  # noqa: E402

# The sixteen keywords the battery substitutes (ward with a cost, as a card
# carries it), and the card-table flag of each: the flag of the keyword
# without its cost.
SUBSTITUTED_KEYWORDS = (
    "flying", "lifelink", "deathtouch", "vigilance", "first strike", "double strike",
    "trample", "haste", "reach", "menace", "defender", "hexproof", "shroud",
    "indestructible", "flash", "ward {2}",
)
KEYWORD_FLAGS = {kw: KW_COL[kw.split(" {")[0]] for kw in SUBSTITUTED_KEYWORDS}
KEYWORDS = list(KEYWORD_FLAGS)

TRIBES = [
    "dragon", "angel", "demon", "sphinx", "hydra", "wurm", "giant",
    "zombie", "goblin", "elf", "human", "soldier", "bird", "lizard",
    "spirit", "beast", "wall", "rat",
]

PT_RE = re.compile(r"^power toughness:\s*(-?\d+)/(-?\d+)\s*$")


def lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip()]


def find_line(ls: Sequence[str], prefix: str) -> int:
    for i, ln in enumerate(ls):
        if ln.startswith(prefix):
            return i
    return -1


def get_field(text: str, prefix: str) -> str | None:
    for ln in lines(text):
        if ln.startswith(prefix):
            return ln[len(prefix):].strip()
    return None


def set_field(text: str, prefix: str, value: str) -> str:
    """``text`` with its first ``prefix`` line rewritten; unchanged when it has none."""
    ls = lines(text)
    i = find_line(ls, prefix)
    if i < 0:
        return text
    ls[i] = f"{prefix} {value}"
    return "\n".join(ls)


def set_cost(text: str, cost: str) -> str:
    return set_field(text, "mana cost:", cost)


def set_pt(text: str, power: int, toughness: int) -> str:
    return set_field(text, "power toughness:", f"{power}/{toughness}")


def has_literal_pt(text: str) -> bool:
    """True for a plain ``N/M`` statline (not ``*/1+*``, ``X/X``, ...)."""
    pt = next((ln for ln in lines(text) if ln.startswith("power toughness:")), "")
    return bool(PT_RE.match(pt))


def ability_lines(text: str) -> list[int]:
    return [i for i, ln in enumerate(lines(text)) if ln.startswith(ABILITY_PREFIXES)]


def replace_in_line(text: str, index: int, new_line: str) -> str:
    ls = lines(text)
    ls[index] = new_line
    return "\n".join(ls)


def _static_slot(ls: Sequence[str]) -> int:
    """Where a new static line goes: after the last static, else after the
    statline, types or mana cost line, else at the end."""
    st = [i for i, ln in enumerate(ls) if ln.startswith("static:")]
    if st:
        return st[-1] + 1
    found = (find_line(ls, pref) for pref in ("power toughness:", "types:", "mana cost:"))
    return next((i + 1 for i in found if i >= 0), len(ls))


def _insert_slot(ls: Sequence[str], new_line: str) -> int:
    """Canonical insertion index for ``new_line``: statics stay in field order."""
    return _static_slot(ls) if new_line.startswith("static:") else len(ls)


def add_line(text: str, new_line: str) -> str:
    ls = lines(text)
    ls.insert(_insert_slot(ls, new_line), new_line)
    return "\n".join(ls)


def drop_line(text: str, index: int) -> str:
    ls = lines(text)
    del ls[index]
    return "\n".join(ls)


def type_words(types_line: str) -> list[str]:
    """The words of a ``types:`` line."""
    return Line.parse(types_line).value.split()


def _one_tribe(subs: list[str]) -> bool:
    return len(subs) == 1 and subs[0] in TRIBES


def sole_tribe(text: str) -> tuple[int, str] | None:
    """``(types-line index, tribe)`` for a creature whose only subtype is one of
    :data:`TRIBES`; None otherwise."""
    for i, ln in enumerate(lines(text)):
        if not ln.startswith("types:"):
            continue
        words = type_words(ln)
        subs = subtypes(words)
        if "creature" in words and _one_tribe(subs):
            return i, subs[0]
        return None
    return None


class PlainCost(NamedTuple):
    """A plain mana cost: its generic amount and its single-colour pips as
    written (``{W}{U}``, empty for a generic-only cost)."""

    generic: int
    pips: str

    @property
    def first_colour(self) -> str:
        """The colour letter of the first pip: ``W`` for ``{W}{U}``."""
        return self.pips[1]


def parse_cost(cost: str) -> PlainCost | None:
    """``(generic, pips)`` for a plain cost (one optional generic symbol first,
    then single-colour pips, nothing else), else None: ``{2}{W}{U}`` is
    ``(2, "{W}{U}")``."""
    symbols = mana_cost_symbols(cost)
    if not symbols or "".join(f"{{{s}}}" for s in symbols) != cost:
        return None
    generic = int(symbols.pop(0)) if symbols[0].isdigit() else 0
    if not all(s in ("W", "U", "B", "R", "G") for s in symbols):
        return None
    return PlainCost(generic, "".join(f"{{{s}}}" for s in symbols))


def fmt_cost(k: int, pips: str) -> str:
    if k == 0:
        return pips if pips else "{0}"
    return f"{{{k}}}{pips}"


class CardClass(StrEnum):
    """The class a cost sweep reads a card in (C10, C11): the first that fits
    of a vanilla creature (``Card.is_vanilla``), any other creature, an instant
    or sorcery, and anything else."""

    VANILLA_CREATURE = "vanilla creature"
    CREATURE_WITH_TEXT = "creature with text"
    NONCREATURE_SPELL = "noncreature spell"
    OTHER_PERMANENT = "other permanent"


@dataclass(frozen=True)
class CardCorpus:
    """The fields of every frame row the battery selects base cards on.

    ``text`` is the name-stripped converted text (the frame's ``text``
    column), ``cost`` its ``mana cost:`` value (empty without one), and the
    statline and keyword count come from the card table, a missing keyword
    count read as zero. The text-derived counts are computed on first use.
    """

    text: list[str]
    is_creature: np.ndarray
    power: np.ndarray
    toughness: np.ndarray
    kw_count: np.ndarray
    cost: list[str]

    @classmethod
    def of(cls, frame: pd.DataFrame) -> CardCorpus:
        text = list(frame["text"])
        return cls(
            text=text,
            is_creature=frame["is_creature"].fillna(False).astype(bool).to_numpy(),
            power=pd.to_numeric(frame["power"], errors="coerce").to_numpy(float),
            toughness=pd.to_numeric(frame["toughness"], errors="coerce").to_numpy(float),
            kw_count=pd.to_numeric(frame["kw_count"], errors="coerce").fillna(0).to_numpy(),
            cost=[get_field(t, "mana cost:") or "" for t in text],
        )

    @functools.cached_property
    def cards(self) -> list[Card]:
        return [Card.of(t) for t in self.text]

    @functools.cached_property
    def is_vanilla(self) -> np.ndarray:
        """Vanilla creatures (``Card.is_vanilla``)."""
        return np.array([c.is_vanilla for c in self.cards])

    @functools.cached_property
    def is_spell(self) -> np.ndarray:
        """Instants and sorceries."""
        return np.array([c.is_instant or c.is_sorcery for c in self.cards])

    @functools.cached_property
    def card_class(self) -> np.ndarray:
        """Each card's :class:`CardClass` value."""
        return np.where(self.is_vanilla, CardClass.VANILLA_CREATURE.value,
                        np.where(self.is_creature, CardClass.CREATURE_WITH_TEXT.value,
                                 np.where(self.is_spell, CardClass.NONCREATURE_SPELL.value,
                                          CardClass.OTHER_PERMANENT.value)))

    @property
    def has_statline(self) -> np.ndarray:
        """Cards whose card-table power and toughness are both numbers."""
        return np.isfinite(self.power) & np.isfinite(self.toughness)

    @functools.cached_property
    def n_abilities(self) -> np.ndarray:
        return np.array([len(ability_lines(t)) for t in self.text])

    @functools.cached_property
    def literal_pt(self) -> np.ndarray:
        return np.array([has_literal_pt(t) for t in self.text])

    @functools.cached_property
    def parsed_cost(self) -> list[PlainCost | None]:
        """``(generic, pips)`` per card for a plain cost, else None."""
        return [parse_cost(c) if c else None for c in self.cost]

    @functools.cached_property
    def has_plain_cost(self) -> np.ndarray:
        """Cards whose mana cost is plain (:func:`parse_cost`)."""
        return np.array([p is not None for p in self.parsed_cost], dtype=bool)

    @functools.cached_property
    def has_pip(self) -> np.ndarray:
        """Cards whose plain cost holds at least one coloured pip."""
        return np.array([p is not None and p.pips != "" for p in self.parsed_cost],
                        dtype=bool)


def sample_rows(mask: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    """The rows ``mask`` selects, cut to a sorted random ``cap`` of them when
    there are more; ``rng`` is drawn from only when the cut happens."""
    rows = np.flatnonzero(mask)
    if len(rows) > cap:
        rows = np.sort(rng.choice(rows, cap, replace=False))
    return rows
