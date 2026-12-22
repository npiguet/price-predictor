"""The nine raw and nine shrunk winnability labels of a card, computed from its
counters (FR-011, FR-012), and how much each counts in training (FR-017a)."""

from __future__ import annotations

from dataclasses import dataclass

from price_predictor.domain.value_objects import WUBRG
from sealed.application.winnability_labels._counters import CardCounters

#: The nine labels, in the order of the encoder's outputs and of the
#: winnability-label file's columns.
LABEL_NAMES: tuple[str, ...] = (
    "play_score", "draw_score", "played_rate", "cast_lift",
    *(f"color_lift_{color}" for color in WUBRG),
)


@dataclass(frozen=True)
class WinnabilityLabels:
    """One card's nine raw and nine shrunk winnability labels.

    ``None`` cells signal that the label's slice denominator was zero
    (FR-012). Such cells are written as the empty string in
    ``winnability-labels.txt`` and contribute zero loss at training time.
    ``raw_color_lift`` and ``shrunk_color_lift`` are keyed by WUBRG letter.
    """

    card_name: str
    counters: CardCounters
    raw_play_score: float | None
    shrunk_play_score: float | None
    raw_draw_score: float | None
    shrunk_draw_score: float | None
    raw_played_rate: float | None
    shrunk_played_rate: float | None
    raw_cast_lift: float | None
    shrunk_cast_lift: float | None
    raw_color_lift: dict[str, float | None]
    shrunk_color_lift: dict[str, float | None]


# ── Label arithmetic (FR-011 / FR-012) ──────────────────────────────────


def _safe_div(num: float, denom: float) -> float | None:
    return num / denom if denom > 0 else None


def _play_score(c: CardCounters, k: float) -> tuple[float | None, float | None]:
    """``play_score``: games won minus games lost with the card played, per
    game, over the games its side played first."""
    in_deck_play = c.wins_when_in_deck_played_first + c.losses_when_in_deck_played_first
    play_score_num = c.wins_when_played_played_first - c.losses_when_played_played_first
    raw_play_score = _safe_div(play_score_num, in_deck_play)
    shrunk_play_score = (
        None if in_deck_play == 0
        else play_score_num / (in_deck_play + k)
    )
    return raw_play_score, shrunk_play_score


def _draw_score(c: CardCounters, k: float) -> tuple[float | None, float | None]:
    """``draw_score``: the same over the games its side drew first (primary
    minus played-first)."""
    wins_in_deck_draw = c.wins_when_in_deck - c.wins_when_in_deck_played_first
    losses_in_deck_draw = c.losses_when_in_deck - c.losses_when_in_deck_played_first
    wins_played_draw = c.wins_when_played - c.wins_when_played_played_first
    losses_played_draw = c.losses_when_played - c.losses_when_played_played_first
    in_deck_draw = wins_in_deck_draw + losses_in_deck_draw
    draw_score_num = wins_played_draw - losses_played_draw
    raw_draw_score = _safe_div(draw_score_num, in_deck_draw)
    shrunk_draw_score = (
        None if in_deck_draw == 0
        else draw_score_num / (in_deck_draw + k)
    )
    return raw_draw_score, shrunk_draw_score


def _played_rate(c: CardCounters, k: float) -> tuple[float, float]:
    """``played_rate``: the share of in-deck games the card was played in."""
    in_deck_total = c.wins_when_in_deck + c.losses_when_in_deck
    played_total = c.wins_when_played + c.losses_when_played
    raw_played_rate = played_total / in_deck_total
    shrunk_played_rate = (played_total + k / 2.0) / (in_deck_total + k)
    return raw_played_rate, shrunk_played_rate


def _cast_lift(c: CardCounters, k: float) -> tuple[float | None, float | None]:
    """``cast_lift``: win rate when played minus win rate when not played."""
    half_k = k / 2.0
    played_total = c.wins_when_played + c.losses_when_played
    wins_not_played = c.wins_when_in_deck - c.wins_when_played
    losses_not_played = c.losses_when_in_deck - c.losses_when_played
    not_played_total = wins_not_played + losses_not_played
    if min(played_total, not_played_total) == 0:
        return None, None
    played_rate = c.wins_when_played / played_total
    not_played_rate = wins_not_played / not_played_total
    raw_cast_lift = played_rate - not_played_rate
    shrunk_played = (
        (c.wins_when_played + half_k) / (played_total + k)
    )
    shrunk_not_played = (
        (wins_not_played + half_k) / (not_played_total + k)
    )
    return raw_cast_lift, shrunk_played - shrunk_not_played


def _color_lifts(
    c: CardCounters, k: float,
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    """``color_lift_X`` per WUBRG color: the card's score in decks of that
    color minus its overall (raw and shrunk) score, a score being games won
    minus games lost with the card played, per game.
    """
    in_deck_total = c.wins_when_in_deck + c.losses_when_in_deck
    overall_num = c.wins_when_played - c.losses_when_played
    raw_overall = overall_num / in_deck_total
    shrunk_overall = overall_num / (in_deck_total + k)

    raw_color_lift: dict[str, float | None] = {}
    shrunk_color_lift: dict[str, float | None] = {}
    for idx, color in enumerate(WUBRG):
        in_deck_color = (
            c.wins_when_in_deck_with[idx]
            + c.losses_when_in_deck_with[idx]
        )
        played_with_color_num = (
            c.wins_when_played_with[idx]
            - c.losses_when_played_with[idx]
        )
        if in_deck_color == 0:
            raw_color_lift[color] = None
            shrunk_color_lift[color] = None
            continue
        raw_color_lift[color] = (
            played_with_color_num / in_deck_color - raw_overall
        )
        shrunk_color_lift[color] = (
            played_with_color_num / (in_deck_color + k) - shrunk_overall
        )
    return raw_color_lift, shrunk_color_lift


def winnability_labels(name: str, c: CardCounters, k: float) -> WinnabilityLabels:
    """The nine raw and nine shrunk winnability labels of one card seen in a deck."""
    raw_play_score, shrunk_play_score = _play_score(c, k)
    raw_draw_score, shrunk_draw_score = _draw_score(c, k)
    raw_played_rate, shrunk_played_rate = _played_rate(c, k)
    raw_cast_lift, shrunk_cast_lift = _cast_lift(c, k)
    raw_color_lift, shrunk_color_lift = _color_lifts(c, k)
    return WinnabilityLabels(
        card_name=name,
        counters=c,
        raw_play_score=raw_play_score,
        shrunk_play_score=shrunk_play_score,
        raw_draw_score=raw_draw_score,
        shrunk_draw_score=shrunk_draw_score,
        raw_played_rate=raw_played_rate,
        shrunk_played_rate=shrunk_played_rate,
        raw_cast_lift=raw_cast_lift,
        shrunk_cast_lift=shrunk_cast_lift,
        raw_color_lift=raw_color_lift,
        shrunk_color_lift=shrunk_color_lift,
    )


def shrunk_values(labels: WinnabilityLabels) -> tuple[float | None, ...]:
    """The shrunk labels in the order of ``LABEL_NAMES``."""
    return (
        labels.shrunk_play_score,
        labels.shrunk_draw_score,
        labels.shrunk_played_rate,
        labels.shrunk_cast_lift,
        *(labels.shrunk_color_lift[color] for color in WUBRG),
    )


def label_weights(c: CardCounters, k: float) -> tuple[float, ...]:
    """The FR-017a sample weight of each label, in the order of ``LABEL_NAMES``:
    ``n / (n + k)`` over the ``n`` games it is measured on, 0.0 without any
    (which is exactly what leaves the label's cell empty, FR-012)."""
    in_deck_total = c.wins_when_in_deck + c.losses_when_in_deck
    in_deck_played_first = (
        c.wins_when_in_deck_played_first + c.losses_when_in_deck_played_first)
    played_total = c.wins_when_played + c.losses_when_played
    observations = (
        in_deck_played_first,
        in_deck_total - in_deck_played_first,
        in_deck_total,
        min(played_total, in_deck_total - played_total),
        *(won + lost for won, lost in zip(
            c.wins_when_in_deck_with, c.losses_when_in_deck_with)),
    )
    return tuple(n / (n + k) if n > 0 else 0.0 for n in observations)
