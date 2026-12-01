"""The scorer probes' views of a card: heuristic features and the T2 slices.

``card_features`` is what the scorer and draft probes count decks and value
cards by; ``card_classes`` the card classes the T2 card-value slices cut on.
Both read a :class:`~_domain.card.Card`, so the type tests are word tests.
"""

from __future__ import annotations

import re

from _domain.card import Card

EVASION_KEYWORDS = ("flying", "menace", "fear", "intimidate", "shadow",
                    "horsemanship", "skulk", "unblockable", "can't be blocked")
COMBAT_KEYWORDS = ("first strike", "double strike", "deathtouch", "lifelink",
                   "trample", "vigilance", "haste", "reach")
REMOVAL_PATTERNS = ("destroy target creature", "exile target creature",
                    "destroy target attacking", "destroy target blocking",
                    "damage to any target", "damage to target creature",
                    "gets -", "fights target", "deals damage equal to its power to target",
                    "exile target permanent", "destroy target permanent",
                    "tap target creature", "pacifism")
_ABILITY_PREFIXES = ("spell", "triggered", "activated")

_CLASS_TRICK = re.compile(r"gets? \+\d+/\+\d+ until end of turn")
_CLASS_TOKENS = re.compile(r"create.{0,60}token")


def _stat(value: str) -> float:
    """A power or toughness as a number, 0 when it is not one (``*``)."""
    try:
        return float(value)
    except ValueError:
        return 0.0


def statline_numbers(card: Card) -> tuple[float | None, float | None]:
    """``(power, toughness)`` as numbers (``*`` reads 0), None without a P/T."""
    if not card.pt or "/" not in card.pt:
        return None, None
    power, tough = card.pt.split("/", 1)
    return _stat(power), _stat(tough)


def is_text_vanilla(card: Card) -> bool:
    """A creature with no static, spell, triggered or activated line."""
    return card.is_creature and not any(card.statics) and not any(
        ln.startswith(_ABILITY_PREFIXES) for ln in card.lines)


def _creature_keywords(card: Card, body: str) -> dict:
    statics = " ".join(card.statics)
    if not card.is_creature:
        return {"has_evasion": False, "has_flying": False, "combat_kw_count": 0}
    return {
        "has_evasion": any(k in statics or k in body for k in EVASION_KEYWORDS),
        "has_flying": "flying" in statics,
        "combat_kw_count": sum(1 for k in COMBAT_KEYWORDS if k in statics),
    }


def card_features(card: Card) -> dict:
    """Heuristic per-card features: types, statline, keywords, removal, draw."""
    body = card.body.replace("\n", " ")
    power, tough = statline_numbers(card)
    return {
        "type_line": card.type_line,
        "is_creature": card.is_creature,
        "is_land": card.is_land,
        "is_instant": card.is_instant,
        "is_sorcery": card.is_sorcery,
        "is_artifact": card.is_artifact,
        "is_enchantment": card.is_enchantment,
        "is_planeswalker": card.is_planeswalker,
        "is_aura": card.has_type("aura"),
        "is_equipment": card.has_type("equipment"),
        "power": power,
        "toughness": tough,
        **_creature_keywords(card, body),
        "is_removal": not card.is_creature and any(p in body for p in REMOVAL_PATTERNS),
        "draws_cards": "draw" in body and "card" in body,
        "vanilla": is_text_vanilla(card),
    }


def card_classes(card: Card) -> dict:
    """The card classes the T2 card-value slices cut on."""
    txt = card.lower
    cost = card.cost_text or ""
    return {
        "is_trick": bool(card.is_instant and _CLASS_TRICK.search(txt)),
        "is_counter": "counter target" in txt and "spell" in txt,
        "is_pw": card.is_planeswalker,
        "is_vehicle": card.has_type("vehicle"),
        "makes_tokens": bool(_CLASS_TOKENS.search(txt)),
        "x_cost": "{X}" in cost,
        "hyb": "/" in cost,
        "tok_len": len(txt.split()),
    }
