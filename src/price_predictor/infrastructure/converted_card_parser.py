"""Parse converted card text format into Card domain entities."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import NamedTuple

from price_predictor.domain.card_taxonomy import KNOWN_CARD_TYPES, KNOWN_SUPERTYPES
from price_predictor.domain.card_text import FACE_SEPARATOR, ConvertedCardText
from price_predictor.domain.entities import Card
from price_predictor.domain.value_objects import WUBRG, ManaCost, mana_cost_symbols

logger = logging.getLogger(__name__)

# The ability line kinds the converter writes: the prefixes of `AbilityType`
# in forge-connector, without `text`, which is a header line. A kind that
# numbers its lines writes `kind[N]:` (activated, spell, planeswalker, level,
# option), the others `kind:`.
ABILITY_LINE_KINDS = (
    "activated", "triggered", "static", "replacement", "chapter", "level",
    "alternate cost", "cost reduction", "additional cost", "draft", "spell",
    "planeswalker", "option",
)

# Lines whose values contribute to converted_ability_text and ability_count.
_ABILITY_LINE_RE = re.compile(
    rf"^(?:{'|'.join(map(re.escape, ABILITY_LINE_KINDS))})(?:\[\d+\])?:"
)

# Pattern for the {X}{Y}{Z} mana cost format.
MANA_BRACE_RE = re.compile(r"\{([^}]+)\}")


def convert_mana_cost(raw: str) -> str:
    """Convert brace-delimited mana cost to space-separated Forge format.

    E.g. ``{2}{U}{U}`` becomes ``2 U U``.
    """
    return " ".join(mana_cost_symbols(raw))


_COLOR_LETTER_BY_NAME: dict[str, str] = dict(
    zip(("white", "blue", "black", "red", "green"), WUBRG)
)
_COLORLESS = "colorless"



def _parse_stated_colors(colors_str: str | None) -> frozenset[str] | None:
    """The WUBRG letters a ``colors:`` header line states (``blue``,
    ``white blue``, ``colorless``), or None when the card has no such line.

    Raises ValueError for a word that names no color.
    """
    if colors_str is None:
        return None
    words = colors_str.split()
    if words == [_COLORLESS]:
        return frozenset()
    unknown = [word for word in words if word not in _COLOR_LETTER_BY_NAME]
    if unknown:
        raise ValueError(f"Unrecognized colors line: {colors_str!r}")
    return frozenset(_COLOR_LETTER_BY_NAME[word] for word in words)


def _classify_types(types_str: str) -> tuple[list[str], list[str], list[str]]:
    """Split a converted-format types line into (supertypes, card_types, subtypes).

    The converted format uses lowercase tokens, so each token is title-cased
    before classification against the known sets.
    """
    tokens = types_str.split()
    supertypes: list[str] = []
    card_types: list[str] = []
    subtypes: list[str] = []
    for token in tokens:
        titled = token.title()
        if titled in KNOWN_SUPERTYPES:
            supertypes.append(titled)
        elif titled in KNOWN_CARD_TYPES:
            card_types.append(titled)
        else:
            subtypes.append(titled)
    return supertypes, card_types, subtypes


def parse_converted_text(converted: ConvertedCardText) -> Card:
    """Parse a single converted card text into a Card entity.

    Raises ValueError if the text is empty or missing required fields
    (``name:`` or ``types:``).
    """
    if not converted.text or not converted.text.strip():
        raise ValueError("Card text is empty")

    fields: dict[str, str] = {}
    ability_lines: list[str] = []
    in_front_face = True

    for line in converted.splitlines():
        line = line.strip()
        if not line:
            continue
        if line == FACE_SEPARATOR:
            in_front_face = False
            continue

        # Check for ability lines first — they contribute to converted_ability_text
        ability_match = _ABILITY_LINE_RE.match(line)
        if ability_match:
            # Value is everything after the matched prefix and colon
            colon_idx = line.index(":", ability_match.start())
            value = line[colon_idx + 1:].strip()
            if value:
                ability_lines.append(value)
            continue

        # Header lines are read from the front face only: a back face's
        # characteristics (Westvale Abbey's Ormendahl, a black 9/7) are not
        # the card's.
        colon_idx = line.find(":")
        if in_front_face and colon_idx > 0:
            key = line[:colon_idx].strip().lower()
            value = line[colon_idx + 1:].strip()
            fields.setdefault(key, value)

    # --- Required fields ---
    name = fields.get("name", "").strip()
    if not name:
        raise ValueError("No 'name:' field found in converted card text")

    types_str = fields.get("types", "").strip()
    if not types_str:
        raise ValueError("No 'types:' field found in converted card text")

    supertypes, card_types, subtypes = _classify_types(types_str)
    if not card_types:
        raise ValueError(f"No recognized card types in types line: {types_str}")

    # --- Mana cost ---
    mana_cost_raw = fields.get("mana cost", "").strip()
    mana_cost: ManaCost | None = None
    if mana_cost_raw:
        forge_mana = convert_mana_cost(mana_cost_raw)
        mana_cost = ManaCost.parse(forge_mana)

    # --- Power / Toughness ---
    power: str | None = None
    toughness: str | None = None
    pt_raw = fields.get("power toughness", "").strip()
    if pt_raw and "/" in pt_raw:
        pt_parts = pt_raw.split("/", maxsplit=1)
        power = pt_parts[0].strip()
        toughness = pt_parts[1].strip()

    # --- Loyalty ---
    loyalty = fields.get("loyalty", "").strip() or None

    # --- Stated colors ---
    stated_colors = _parse_stated_colors(fields.get("colors"))

    # --- Converted ability text & ability count ---
    converted_ability_text: str | None = None
    ability_count = len(ability_lines)
    if ability_lines:
        converted_ability_text = "\n".join(ability_lines)

    return Card(
        name=name,
        types=card_types,
        supertypes=supertypes,
        subtypes=subtypes,
        mana_cost=mana_cost,
        converted_ability_text=converted_ability_text,
        keywords=[],
        power=power,
        toughness=toughness,
        loyalty=loyalty,
        layout="normal",
        ability_count=ability_count,
        stated_colors=stated_colors,
    )


def parse_converted_file(path: Path) -> Card | None:
    """Parse a single converted card text file into a Card entity.

    Returns None if the file cannot be read or parsed.
    """
    try:
        converted = ConvertedCardText.from_file(path)
    except OSError as e:
        logger.warning("Failed to read %s: %s", path, e)
        return None

    try:
        return parse_converted_text(converted)
    except (ValueError, TypeError) as e:
        logger.warning("Failed to parse %s: %s", path, e)
        return None


def parse_converted_cards(
    cards_dir: Path,
) -> tuple[list[Card], list[str]]:
    """Parse all converted card .txt files in a directory tree.

    The directory is expected to contain sub-folders organised by first letter.
    Returns ``(cards, errors)`` where *errors* is a list of error messages.

    Raises ValueError if *cards_dir* does not exist or contains no .txt files.
    """
    if not cards_dir.exists():
        raise ValueError(f"Cards directory does not exist: {cards_dir}")

    txt_files = sorted(cards_dir.rglob("*.txt"))
    if not txt_files:
        raise ValueError(f"No .txt files found in: {cards_dir}")

    cards: list[Card] = []
    errors: list[str] = []

    logger.info("Parsing converted card texts...")
    processed = 0
    for txt_file in txt_files:
        card = parse_converted_file(txt_file)
        if card is not None:
            cards.append(card)
        else:
            errors.append(f"Failed to parse: {txt_file}")
        processed += 1
        if processed % 5000 == 0:
            logger.info("Parsing converted cards... %d parsed", processed)

    logger.info("Parsed %d cards total, %d errors", len(cards), len(errors))
    return cards, errors


# ---------------------------------------------------------------------------
# Mana production parsing
# ---------------------------------------------------------------------------

_WUBRG_SET = frozenset(WUBRG)


class ManaProduction(NamedTuple):
    """Mana production facts extracted from activated abilities."""

    colors: frozenset[str]
    produces_colorless: bool
    max_mana_count: int


def parse_mana_production(converted: ConvertedCardText) -> ManaProduction:
    """Parse activated abilities and return what mana the card can produce."""
    colors: set[str] = set()
    produces_colorless = False
    max_mana_count = 0

    for activated_line in converted.activated_lines():
        add_clause = _extract_add_clause(activated_line)
        if add_clause is None:
            continue

        mana_count = 0
        for match in MANA_BRACE_RE.finditer(add_clause):
            symbol = match.group(1).upper()
            if symbol in _WUBRG_SET:
                colors.add(symbol)
                mana_count += 1
            elif symbol == "C":
                produces_colorless = True
                mana_count += 1

        if " or " in add_clause and mana_count > 1:
            mana_count = 1

        max_mana_count = max(max_mana_count, mana_count)

    return ManaProduction(frozenset(colors), produces_colorless, max_mana_count)


def _extract_add_clause(activated_line: str) -> str | None:
    """Extract the ``add …`` portion from an activated ability line."""
    colon_idx = activated_line.find(":")
    if colon_idx < 0:
        return None
    ability_text = activated_line[colon_idx + 1:].lower()
    if "add" not in ability_text:
        return None
    return ability_text[ability_text.index("add"):]
