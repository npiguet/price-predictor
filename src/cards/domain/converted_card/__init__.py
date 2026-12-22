"""A converted card: its text by face and line, the Card parsed from it, the mana it produces.

Hides the face separator, the ability line kinds, how a header line becomes a
field and which words of a types line are types.
"""

from cards.domain.converted_card._card import Card
from cards.domain.converted_card._parser import (
    MANA_BRACE_RE,
    convert_mana_cost,
    parse_converted_text,
    parse_mana_production,
)
from cards.domain.converted_card._power_toughness import is_variable_stat, parse_combat_stat
from cards.domain.converted_card._text import ConvertedCardText, ForgeCardScript

__all__ = [
    "MANA_BRACE_RE",
    "Card",
    "ConvertedCardText",
    "ForgeCardScript",
    "convert_mana_cost",
    "is_variable_stat",
    "parse_combat_stat",
    "parse_converted_text",
    "parse_mana_production",
]
