"""Decks laid out for reading: a header with the score, then one card per line."""

from __future__ import annotations

from price_predictor.domain.value_objects import ManaCost
from sealed.infrastructure.card_files import ConvertedCards


def format_decks_for_display(
    decks: list[list[str]], cards: ConvertedCards, scores: list[float],
) -> str:
    """Format decks for human inspection: one card per line with mana cost,
    blank-line-separated, with a `=== Deck N  score=X.XXXX ===` header.

    Cards within each deck are sorted by mana value ascending, with lands
    (no mana cost) grouped at the bottom and ties broken by name.
    """
    cost_cache: dict[str, str] = {}

    def cost_for(name: str) -> str:
        if name not in cost_cache:
            converted = cards.text(name)
            cost_cache[name] = (converted.mana_cost_line() if converted else None) or ""
        return cost_cache[name]

    lines: list[str] = []
    for i, deck in enumerate(decks):
        score = scores[i] if i < len(scores) else 0.0
        lines.append(f"=== Deck {i + 1}  score={score:+.4f} ===")
        deck_with_costs = [(card, cost_for(card)) for card in deck]
        deck_with_costs.sort(key=lambda pair: (pair[1] == "", _mana_value(pair[1]), pair[0]))
        for card, cost in deck_with_costs:
            lines.append(f"{card:<32}{cost}".rstrip())
        lines.append("")

    return "\n".join(lines)


def _mana_value(cost: str) -> int:
    """The mana value (CR 202.3) of a cost string like ``{2}{R}{R}``; 0 for a
    card without one."""
    mana = ManaCost.parse_braces(cost)
    return int(mana.total_mana_value) if mana is not None else 0
