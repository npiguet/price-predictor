"""A card as the scripts read it: one converted card text, parsed once.

:class:`Card` wraps ``price_predictor.domain.card_text.ConvertedCardText``
with the fields every probe family reads: the name, the type line as words,
the mana cost through ``ManaCost`` and ``cost_colours``, power and toughness,
the static lines and the rest of the text. The text fields are lower-cased, as
every family reads them; the mana cost keeps the case ``ManaCost`` reads.

A field a card holds once per face (a split, adventure or transforming card
writes its second face after a bare ``ALTERNATE`` line) is read from its first
line, the front face's; :attr:`Card.lines` holds every face.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from _domain import card_rules
from price_predictor.domain.card_text import ConvertedCardText
from price_predictor.domain.value_objects import ManaCost, cost_colours

TYPE_WORDS = frozenset({
    "artifact", "battle", "conspiracy", "creature", "dungeon", "emblem",
    "enchantment", "instant", "kindred", "land", "phenomenon", "plane",
    "planeswalker", "scheme", "sorcery", "tribal", "vanguard",
})
SUPERTYPE_WORDS = frozenset({
    "basic", "elite", "host", "legendary", "ongoing", "snow", "world",
})

# The prefixes of the lines that hold a card's abilities.
ABILITY_PREFIXES = ("static:", "spell[", "activated[", "triggered", "replacement")
# The lines that name a card rather than say what it does.
HEADER_KEYS = ("name", "mana cost", "colors", "types")
_HEADER_PREFIXES = tuple(f"{key}:" for key in HEADER_KEYS)
_STATLINE = re.compile(r"^(-?\d+)/(-?\d+)$")
_SECOND_FACE = "alternate"
# The lines of a vanilla creature besides its name: nothing but what it is.
_VANILLA_KEYS = ("mana cost", "power toughness", "types")


def subtypes(type_words: tuple[str, ...] | list[str]) -> list[str]:
    """The words of a type line that are neither card types nor supertypes."""
    return [w for w in type_words if w not in TYPE_WORDS and w not in SUPERTYPE_WORDS]


@dataclass(frozen=True)
class Line:
    """One non-blank line: its key without the ability index (``spell`` for
    ``spell[1]``; empty for a line without a colon) and its stripped value
    (the whole line when it has no key)."""

    key: str
    value: str

    @classmethod
    def parse(cls, line: str) -> Line:
        if ":" not in line:
            return cls("", line.strip())
        head, value = line.split(":", 1)
        return cls(head.strip().split("[")[0], value.strip())


@dataclass(frozen=True, eq=False)
class Card:
    """A converted card, with its embedding where a probe family reads one."""

    text: ConvertedCardText
    embedding: np.ndarray | None = field(default=None, repr=False)

    @classmethod
    def of(cls, text: str, embedding: np.ndarray | None = None) -> Card:
        return cls(ConvertedCardText(text), embedding)

    # ── the text ─────────────────────────────────────────────────────────

    @cached_property
    def lower(self) -> str:
        """The whole text, lower-cased."""
        return self.text.text.lower()

    @cached_property
    def raw_lines(self) -> tuple[str, ...]:
        """Every lower-cased line, blank ones included."""
        return tuple(self.lower.splitlines())

    @cached_property
    def lines(self) -> tuple[str, ...]:
        """The non-blank lower-cased lines, every face."""
        return tuple(ln.rstrip() for ln in self.raw_lines if ln.strip())

    @cached_property
    def entries(self) -> tuple[Line, ...]:
        """:attr:`lines`, each split into key and value."""
        return tuple(Line.parse(ln) for ln in self.lines)

    def values(self, key: str) -> tuple[str, ...]:
        """The value of every line with this key, in order."""
        return tuple(e.value for e in self.entries if e.key == key)

    @cached_property
    def front_entries(self) -> tuple[Line, ...]:
        """:attr:`entries` of the front face: those before an ``ALTERNATE`` line."""
        cut = self.lines.index(_SECOND_FACE) if self.has_second_face else len(self.lines)
        return self.entries[:cut]

    def field(self, key: str) -> str | None:
        """The front face's value under ``key``, or None when it has none."""
        return next((e.value for e in self.front_entries if e.key == key), None)

    @cached_property
    def body(self) -> str:
        """The text without its name, mana cost, colors and types lines (blank
        lines kept), joined by newlines: what the card does."""
        return "\n".join(ln for ln in self.raw_lines if not ln.startswith(_HEADER_PREFIXES))

    @cached_property
    def has_second_face(self) -> bool:
        """Whether the text holds a second face after an ``ALTERNATE`` line."""
        return _SECOND_FACE in self.lines

    # ── name and types ───────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return self.field("name") or ""

    @property
    def type_line(self) -> str:
        """The front face's ``types:`` value, empty without one."""
        return self.field("types") or ""

    @cached_property
    def type_words(self) -> tuple[str, ...]:
        return tuple(self.type_line.split())

    @property
    def subtypes(self) -> list[str]:
        return subtypes(self.type_words)

    def has_type(self, word: str) -> bool:
        """Whether ``word`` is one of the type line's words (a word, never a
        substring: ``land`` is not in ``island``)."""
        return word in self.type_words

    @property
    def is_creature(self) -> bool:
        return self.has_type("creature")

    @property
    def is_land(self) -> bool:
        return self.has_type("land")

    @property
    def is_instant(self) -> bool:
        return self.has_type("instant")

    @property
    def is_sorcery(self) -> bool:
        return self.has_type("sorcery")

    @property
    def is_artifact(self) -> bool:
        return self.has_type("artifact")

    @property
    def is_enchantment(self) -> bool:
        return self.has_type("enchantment")

    @property
    def is_planeswalker(self) -> bool:
        return self.has_type("planeswalker")

    # ── mana cost ────────────────────────────────────────────────────────

    @cached_property
    def cost_text(self) -> str | None:
        """The front face's ``mana cost:`` value as written (``{2}{W/U}``),
        None when missing or empty."""
        front = self.text.text.split("\nALTERNATE\n", 1)[0]
        return ConvertedCardText(front).mana_cost_line()

    @cached_property
    def mana_cost(self) -> ManaCost | None:
        return ManaCost.parse_braces(self.cost_text)

    @property
    def mana_value(self) -> float:
        """The mana value (CR 202.3), 0 without a mana cost."""
        return self.mana_cost.total_mana_value if self.mana_cost is not None else 0.0

    @property
    def colours(self) -> frozenset[str]:
        """The mana cost's colours (CR 105.2, 202.2)."""
        return cost_colours(self.cost_text)

    # ── body ─────────────────────────────────────────────────────────────

    @property
    def pt(self) -> str | None:
        """The front face's ``power toughness:`` value as written (``2/2``,
        ``*/1+*``), None without one."""
        return self.field("power toughness")

    @cached_property
    def statline(self) -> tuple[int, int] | None:
        """``(power, toughness)`` for a plain numeric statline, None otherwise."""
        m = _STATLINE.match(self.pt or "")
        return (int(m.group(1)), int(m.group(2))) if m else None

    @property
    def statics(self) -> tuple[str, ...]:
        """The ``static:`` values: the keywords and static abilities."""
        return self.values("static")

    def has_keyword(self, keyword: str) -> bool:
        """Whether a static line holds ``keyword`` (lower-case)."""
        return any(keyword in s for s in self.statics)

    @cached_property
    def unnamed(self) -> str:
        """:attr:`lines` without the name lines, joined by newlines."""
        return "\n".join(ln for ln in self.lines if not ln.startswith("name:"))

    # ── card classes ─────────────────────────────────────────────────────

    @property
    def is_noncreature_nonland(self) -> bool:
        return not self.is_creature and not self.is_land

    @property
    def is_artifact_or_enchantment(self) -> bool:
        """An artifact or enchantment (an equipment, an aura): a card that
        can hold a creature down on its own."""
        return self.is_artifact or self.is_enchantment

    @cached_property
    def is_vanilla(self) -> bool:
        """A vanilla creature in the MTG sense: no rules text, only its name,
        mana cost, types and a numeric P/T line."""
        keys = sorted(e.key for e in self.entries if e.key not in ("name", "colors"))
        return self.is_creature and self.statline is not None and keys == list(_VANILLA_KEYS)

    @cached_property
    def removal_kind(self) -> str | None:
        """The kind of removal the card's text is, by the first rule it
        matches (sweeper, destroy/exile/steal, fight, damage, shrink, edict,
        lockdown; ``card_rules.REMOVAL_RULES``), None for no removal."""
        return card_rules.removal_kind(self.body, self.is_artifact_or_enchantment)

    @property
    def is_removal(self) -> bool:
        """Removal of any kind, on any card (creatures included)."""
        return self.removal_kind is not None

    @property
    def is_creature_buff(self) -> bool:
        """A creature aura, an equipment, or +1/+1 counters put on a target."""
        aura = self.has_type("aura") and "enchant creature" in self.body
        return (aura or self.has_type("equipment")
                or bool(card_rules.PLUS_COUNTERS.search(self.body)))

    @cached_property
    def is_combat_trick(self) -> bool:
        """A noncreature, nonland, non-planeswalker card that is no removal and
        meets T8's combat-trick rules (``card_rules.trick_rule``), or T8's
        residual rule: an instant targeting a creature that is no creature buff
        and no other archetype (``card_rules.residual_trick``)."""
        return (self.is_noncreature_nonland and not self.is_planeswalker and not self.is_removal
                and (card_rules.trick_rule(self.body, self.is_instant,
                                           self.is_artifact_or_enchantment)
                     or self._is_residual_trick))

    @property
    def _is_residual_trick(self) -> bool:
        return (self.is_instant and not self.is_creature_buff
                and card_rules.residual_trick(self.body))

    @cached_property
    def is_mana_rock(self) -> bool:
        """A noncreature, nonland artifact with a ``{T}`` ability that adds mana."""
        return (self.is_artifact and self.is_noncreature_nonland
                and card_rules.taps_for_mana(self.unnamed))
