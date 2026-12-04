"""The nine outputs of ``train-encoder``'s five label heads, one per
winnability label: their order (tensor index to output name), and per card
the value each output is trained toward and the FR-017a sample weight it
carries. Each output predicts one label: the four scalar labels have a
head each, the five ``color_lift`` ones share one five-output head.
"""

from __future__ import annotations

from sealed.application.encoder_labels import WinnabilityLabels
from sealed.domain.encoder_model import COLOR_ORDER

# Label ordering — tensor index → label name. Matches the column order in
# ``winnability-labels.txt`` and the FR-017 / FR-017a label list.
_SCALAR_LABEL_NAMES: tuple[str, ...] = (
    "play_score", "draw_score", "played_rate", "cast_lift",
)
_COLOR_LIFT_LABEL_NAMES: tuple[str, ...] = tuple(
    f"color_lift_{c}" for c in COLOR_ORDER
)
_LABEL_NAMES: tuple[str, ...] = _SCALAR_LABEL_NAMES + _COLOR_LIFT_LABEL_NAMES
N_LABELS: int = len(_LABEL_NAMES)  # 9
_COLOR_LIFT_OFFSET: int = len(_SCALAR_LABEL_NAMES)  # 4


# ── Per-card label / weight / mask tensors ──────────────────────────────


def _label_value(lbl: WinnabilityLabels, label_idx: int) -> float | None:
    if label_idx == 0:
        return lbl.shrunk_play_score
    if label_idx == 1:
        return lbl.shrunk_draw_score
    if label_idx == 2:
        return lbl.shrunk_played_rate
    if label_idx == 3:
        return lbl.shrunk_cast_lift
    color = COLOR_ORDER[label_idx - _COLOR_LIFT_OFFSET]
    return lbl.shrunk_color_lift[color]


def _per_label_weight(lbl: WinnabilityLabels, label_idx: int, k: float) -> float:
    """FR-017a per-label sample weight for one card.

    Returns 0.0 when the label's slice denominator is zero (which is
    exactly the condition that makes the cell empty per FR-012).
    """
    c = lbl.counters
    if label_idx == 0:
        n = c.wins_when_in_deck_played_first + c.losses_when_in_deck_played_first
    elif label_idx == 1:
        n = (
            (c.wins_when_in_deck - c.wins_when_in_deck_played_first)
            + (c.losses_when_in_deck - c.losses_when_in_deck_played_first)
        )
    elif label_idx == 2:
        n = c.wins_when_in_deck + c.losses_when_in_deck
    elif label_idx == 3:
        played_total = c.wins_when_played + c.losses_when_played
        in_deck_total = c.wins_when_in_deck + c.losses_when_in_deck
        n = min(played_total, in_deck_total - played_total)
    else:
        idx = label_idx - _COLOR_LIFT_OFFSET  # 0..4 == _COLOR_INDEX value
        n = c.wins_when_in_deck_with[idx] + c.losses_when_in_deck_with[idx]
    if n <= 0:
        return 0.0
    return n / (n + k)
