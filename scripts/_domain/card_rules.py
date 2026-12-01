"""The text rules the card classes of :class:`~_domain.card.Card` read.

Each rule reads lower-cased converted text. They are kept apart from ``Card``
so a probe that reports by rule (T8's first-match archetype table) can apply
them in its own order.
"""

from __future__ import annotations

import re

# What follows "add" in a mana ability: a mana symbol, maybe after a count or
# "that much" ({G}, six {G}), or mana in words (one mana, X mana, mana equal
# to ...), or "an amount of {G}".
MANA_PRODUCED = r"(?:(?:\w+ ){0,2}\{|(?:\w+ )?mana\b|an amount of)"
TAPS_FOR_MANA = re.compile(r"\{t\}[^\n]*:\s*add " + MANA_PRODUCED)


def taps_for_mana(text: str) -> bool:
    """Whether a line holds a ``{T}`` ability that adds mana."""
    return bool(TAPS_FOR_MANA.search(text))
