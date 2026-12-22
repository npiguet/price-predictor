"""Perturbing a Forge card script into a card that never existed.

Real cards cluster (most damage spells deal 2, 3 or 4), so an altered card that
deals 7 breaks a memorized phrase without inventing a mechanic. Perturbations
are kept small: a numeric shift of up to ±3 or a doubling, floored at one, or
a selector swapped from a whitelist. A signed value (``NumAtt$ +2``, ``NumDef$
-2``) keeps its sign and a magnitude of at least one, so a pump stays a pump and
a debuff a debuff. A deck-building hint (``DeckHints:``, ``DeckNeeds:``,
``DeckHas:``, an ``AIPreference`` SVar) is never perturbed: it changes what the
AI prefers to deck or pay, not what the card does.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from enum import StrEnum

#: Selectors safe to swap between. Every one is a real Forge restriction that
#: composes with any card type, so a swap yields a script Forge can load.
SELECTOR_WHITELIST: tuple[str, ...] = (
    "Creature", "Artifact", "Enchantment", "Land", "Permanent",
    "Creature.attacking", "Creature.blocking", "Creature.tapped",
    "Creature.untapped", "Creature.YouCtrl", "Creature.OppCtrl",
    "Permanent.YouCtrl", "Permanent.OppCtrl", "Card.YouOwn",
)

#: How far a numeric shift may move a parameter.
MAX_NUMERIC_SHIFT = 3

#: Script parameter keys whose value is a number worth perturbing. Deliberately
#: a whitelist: a shifted ``CounterType`` or ``ValidCards`` would produce a
#: script that fails to load rather than a card that plays differently.
NUMERIC_PARAM_KEYS: frozenset[str] = frozenset({
    "NumDmg", "NumCards", "LifeAmount", "CounterNum", "NumAtt", "NumDef",
    "Amount", "Num", "NumCounters", "NumTimes", "PowerBonus", "ToughnessBonus",
})

#: A ``Key$ value`` pair on a Forge *source* line, not a converted chain, so
#: not :func:`effects.domain.script_text.params`: a source line opens with its
#: kind (``A:SP$``, ``SVar:DBDraw:DB$``, ``DeckHints:Type$``), and the key is
#: the word just before ``$`` -- the form :func:`_apply` rewrites by.
_PARAM_RE = re.compile(r"(\w+)\$\s*([^|]+?)(?=\s*\||\s*$)")


#: Line kinds that only steer the AI's deck building or cost choice: a swap
#: there changes nothing in a game.
NON_GAMEPLAY_LINE_PREFIXES: tuple[str, ...] = (
    "DeckHints:", "DeckNeeds:", "DeckHas:", "SVar:AIPreference:", "AIPreference:",
)

#: A signed number as a source script writes a pump or a debuff: ``+2``, ``-2``.
_SIGNED_RE = re.compile(r"[+-]\d+")


class PerturbationKind(StrEnum):
    SHIFT = "numeric-shift"
    DOUBLE = "numeric-double"
    SELECTOR = "selector-swap"


@dataclass(frozen=True, slots=True)
class Perturbation:
    """One change to one script line."""

    kind: PerturbationKind
    key: str
    original: str
    replacement: str

    def describe(self) -> str:
        return f"{self.kind}: {self.key}${self.original} -> {self.replacement}"


def numeric_params(script_text: str) -> dict[str, int]:
    """Whitelisted numeric parameters of a script line, by key; a signed value
    (``+2``, ``-2``) reads as its number."""
    return {key: int(value) for key, value in _numeric_values(script_text).items()}


def _numeric_values(script_text: str) -> dict[str, str]:
    """Whitelisted numeric parameters of a script line, by key, as written."""
    found: dict[str, str] = {}
    for key, value in _PARAM_RE.findall(script_text):
        stripped = value.strip()
        if key in NUMERIC_PARAM_KEYS and _is_number(stripped):
            found[key] = stripped
    return found


def _is_number(written: str) -> bool:
    """An unsigned or signed whole number as a source script writes it."""
    return written.isdigit() or bool(_SIGNED_RE.fullmatch(written))


def _is_gameplay_line(script_text: str) -> bool:
    return not script_text.lstrip().startswith(NON_GAMEPLAY_LINE_PREFIXES)


#: Parameters that select cards and do not start or end with ``Valid``.
_SELECTING_KEYS: frozenset[str] = frozenset({
    "ChangeType", "Affected", "IsPresent", "ConditionPresent", "UntapType", "UnlessType",
    "RepeatCards", "RepeatPresent", "TopCardOfLibraryIs", "CardChoices", "AITgts",
    "AttachedTo", "SacCost", "DiscardCost",
})


def selects_cards(key: str) -> bool:
    """Whether a script parameter's value is a card selector: a ``Valid…`` or
    ``…Valid`` key, or one of :data:`_SELECTING_KEYS`. A duration
    (``Duration$ Permanent``), a type name (``Type$``, ``Types$``,
    ``AddType$``), a chain label (``SubAbility$``) or a description can read
    like a whitelisted selector and is none."""
    return key.startswith("Valid") or key.endswith("Valid") or key in _SELECTING_KEYS


def selector_params(script_text: str) -> dict[str, str]:
    """Card-selecting parameters whose value is a selector this module knows
    how to swap."""
    found: dict[str, str] = {}
    for key, value in _PARAM_RE.findall(script_text):
        stripped = value.strip()
        if stripped in SELECTOR_WHITELIST and selects_cards(key):
            found[key] = stripped
    return found


def shift(value: int, rng: random.Random) -> int:
    """Move a number by up to ±3, floored at one (FR-058b): Forge rejects a
    negative, and a zero can turn a free ability into one that changes
    nothing, which the Forge AI activates again without end."""
    delta = rng.randint(-MAX_NUMERIC_SHIFT, MAX_NUMERIC_SHIFT)
    return max(1, value + delta)


def double(value: int) -> int:
    """Double a number, floored at one, as :func:`shift`."""
    return max(1, value * 2)


def _perturbed_number(written: str, kind: PerturbationKind, rng: random.Random) -> str:
    """``written`` shifted or doubled, never to zero. An unsigned count is at
    least one; a signed one keeps its sign and a magnitude of at least one, written with
    the sign, so a +2 pump stays a pump and a -2 debuff a debuff."""
    if written[0] not in "+-":
        value = int(written)
        return str(shift(value, rng) if kind == PerturbationKind.SHIFT else double(value))
    sign, magnitude = written[0], int(written[1:])
    changed = shift(magnitude, rng) if kind == PerturbationKind.SHIFT else double(magnitude)
    return f"{sign}{changed}"


def perturb(
    script_text: str, rng: random.Random,
) -> tuple[str, Perturbation] | None:
    """Apply one perturbation to ``script_text``.

    Returns the perturbed script and what changed, or None when the line has
    nothing this module knows how to perturb.
    """
    if not _is_gameplay_line(script_text):
        return None
    numbers = _numeric_values(script_text)
    selectors = selector_params(script_text)
    choices: list[str] = []
    if numbers:
        choices += [PerturbationKind.SHIFT, PerturbationKind.DOUBLE]
    if selectors:
        choices.append(PerturbationKind.SELECTOR)
    if not choices:
        return None

    kind = rng.choice(choices)
    if kind == PerturbationKind.SELECTOR:
        perturbation: Perturbation | None = _swapped_selector(selectors, rng)
    else:
        perturbation = _changed_number(numbers, kind, rng)
    if perturbation is None:
        return None
    return _apply(script_text, perturbation), perturbation


def _swapped_selector(selectors: dict[str, str], rng: random.Random) -> Perturbation:
    key = rng.choice(sorted(selectors))
    original = selectors[key]
    alternatives = [s for s in SELECTOR_WHITELIST if s != original]
    replacement = rng.choice(alternatives)
    return Perturbation(PerturbationKind.SELECTOR, key, original, replacement)


def _changed_number(
    numbers: dict[str, str], kind: PerturbationKind, rng: random.Random,
) -> Perturbation | None:
    key = rng.choice(sorted(numbers))
    original = numbers[key]
    replacement = _perturbed_number(original, kind, rng)
    if replacement == original:
        # A shift of zero is not an altered card; try the other perturbation.
        kind = PerturbationKind.DOUBLE
        replacement = _perturbed_number(original, kind, rng)
        if replacement == original:
            return None
    return Perturbation(kind, key, original, replacement)


def _apply(script_text: str, perturbation: Perturbation) -> str:
    """Rewrite one ``Key$ Value`` pair, leaving the rest of the line alone.

    The key starts at a word boundary, so ``Num$`` never rewrites an earlier
    ``CounterNum$`` holding the same value."""
    pattern = re.compile(
        rf"(?<!\w)({re.escape(perturbation.key)}\$\s*){re.escape(perturbation.original)}"
        rf"(?=\s*\||\s*$)"
    )
    return pattern.sub(rf"\g<1>{perturbation.replacement}", script_text, count=1)


#: Hex digits of a perturbed script's SHA-256 an altered card's name carries.
ALTERED_CARD_DIGEST_LENGTH = 8


def altered_card_digest(script_lines: list[str]) -> str:
    """The first :data:`ALTERED_CARD_DIGEST_LENGTH` hex digits of the SHA-256 of a
    perturbed script, its lines joined by newlines with a final newline, before
    the altered card's own name is written into it (FR-058b)."""
    text = "\n".join(script_lines) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:ALTERED_CARD_DIGEST_LENGTH]


def altered_card_name(card_name: str, digest: str) -> str:
    """The name an altered-card script is filed under: its source card and its
    perturbed script's :func:`altered_card_digest` (FR-058b).

    The digest makes the name the script's: two runs perturbing a card alike
    name it alike, and two perturbing it differently never share a name, so
    an altered-card file is never rewritten under its name. Suffixed with words
    rather than parentheses: Forge reads a parenthesised suffix on a
    deck-list line as a set code, and no filename sanitizer strips brackets.
    """
    return f"{card_name} Altered {digest}"


#: The words :func:`altered_card_name` appends, in any case: a sidecar's
#: ``card`` holds the name folded.
_ALTERED_SUFFIX = re.compile(
    rf" altered [0-9a-f]{{{ALTERED_CARD_DIGEST_LENGTH}}}$", re.IGNORECASE)


def altered_card_source(name: str) -> str | None:
    """The source card's name an altered card's name (:func:`altered_card_name`,
    in any case) was made from; None for a name no altered card has."""
    source, found = _ALTERED_SUFFIX.subn("", name)
    return source if found else None


def script_card_name(lines: list[str]) -> str | None:
    """The card name a Forge script's first ``Name:`` line declares."""
    for line in lines:
        if line.startswith("Name:"):
            return line[len("Name:"):].strip()
    return None


def script_mana_cost(lines: list[str]) -> str | None:
    """The mana cost a Forge script's first ``ManaCost:`` line declares,
    brace-delimited like the converted corpus (``"2 R R"`` -> ``"{2}{R}{R}"``);
    None where it declares none.

    The deck builder reads a cost through ``ManaCost.parse_braces``, which extracts
    ``{...}`` groups, so an unwrapped cost silently parses as costless.
    ``"no cost"`` round-trips to the literal ``ManaCost.parse`` special-cases.
    """
    cost = next(
        (line.split(":", 1)[1] for line in lines if line.startswith("ManaCost:")), "",
    )
    return "".join(f"{{{shard}}}" for shard in cost.split()) or None


def renamed_script(lines: list[str], name: str) -> list[str]:
    """Give the altered card its own name so Forge files it as a separate card.

    Only the first ``Name:`` line is rewritten; a later one belongs to another
    face, which :func:`is_multi_face` keeps out of an altered card anyway.
    """
    renamed = list(lines)
    first = next(
        (index for index, line in enumerate(renamed) if line.startswith("Name:")),
        None,
    )
    if first is not None:
        renamed[first] = f"Name:{name}"
    return renamed


#: The lines that open another face of a script: ``ALTERNATE`` (every
#: double-faced, split, adventure, modal, flip, omen, prepare and meld-result
#: card) and ``SPECIALIZE:<COLOR>`` (the five faces of a Specialize card).
_FACE_SEPARATORS = ("ALTERNATE", "SPECIALIZE:")


def is_multi_face(source_lines: list[str]) -> bool:
    """Whether a Forge script declares more than one card face, behind
    ``ALTERNATE`` or ``SPECIALIZE:``.

    Such a card is never varied: renaming rewrites only the first ``Name:``
    line, and faces that disagree make ``StaticData`` throw while building the
    whole card database, killing every Forge startup that sees the script.
    """
    return any(
        line.strip().startswith(_FACE_SEPARATORS) for line in source_lines
    )
