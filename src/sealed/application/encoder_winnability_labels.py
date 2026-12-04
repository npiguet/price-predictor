"""The ``winnability-labels.txt`` writer: the winnability-label snapshot
``train-encoder`` writes for inspection (FR-013a).
"""

from __future__ import annotations

from pathlib import Path

from sealed.application.encoder_labels import WinnabilityLabelMap, WinnabilityLabels
from sealed.domain.encoder_model import COLOR_ORDER

_WINNABILITY_LABELS_FILENAME: str = "winnability-labels.txt"


# ── winnability-labels.txt writer (FR-013a, Decision D-15) ────────────────


def _format_cell(value: float | None) -> str:
    return "" if value is None else f"{value:.5f}"


_WINNABILITY_LABELS_HEADER_FIELDS: tuple[str, ...] = (
    "card_name",
    "wins_when_played", "wins_when_in_deck",
    "losses_when_played", "losses_when_in_deck",
    "raw_play_score", "shrunk_play_score",
    "raw_draw_score", "shrunk_draw_score",
    "raw_played_rate", "shrunk_played_rate",
    "raw_cast_lift", "shrunk_cast_lift",
    "raw_color_lift_W", "shrunk_color_lift_W",
    "raw_color_lift_U", "shrunk_color_lift_U",
    "raw_color_lift_B", "shrunk_color_lift_B",
    "raw_color_lift_R", "shrunk_color_lift_R",
    "raw_color_lift_G", "shrunk_color_lift_G",
)
_WINNABILITY_LABELS_HEADER: str = ";".join(_WINNABILITY_LABELS_HEADER_FIELDS)


def _sort_key(lbl: WinnabilityLabels) -> tuple[int, float, str]:
    """Sort by ``shrunk_play_score`` descending, empty cells at the end.

    Returned tuple is consumed with ``reverse=False``: the leading
    integer puts non-empty values first; the negated float reverses
    descending order; the trailing card name breaks ties stably.
    """
    if lbl.shrunk_play_score is None:
        return (1, 0.0, lbl.card_name)
    return (0, -lbl.shrunk_play_score, lbl.card_name)


def _write_winnability_labels(labels: WinnabilityLabelMap, path: Path) -> None:
    """Write the winnability-label snapshot in the FR-013a 23-column schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(labels.values(), key=_sort_key)
    lines = [_WINNABILITY_LABELS_HEADER]
    for lbl in rows:
        c = lbl.counters
        fields_out = [
            lbl.card_name,
            str(c.wins_when_played), str(c.wins_when_in_deck),
            str(c.losses_when_played), str(c.losses_when_in_deck),
            _format_cell(lbl.raw_play_score),
            _format_cell(lbl.shrunk_play_score),
            _format_cell(lbl.raw_draw_score),
            _format_cell(lbl.shrunk_draw_score),
            _format_cell(lbl.raw_played_rate),
            _format_cell(lbl.shrunk_played_rate),
            _format_cell(lbl.raw_cast_lift),
            _format_cell(lbl.shrunk_cast_lift),
        ]
        for color in COLOR_ORDER:
            fields_out.append(_format_cell(lbl.raw_color_lift[color]))
            fields_out.append(_format_cell(lbl.shrunk_color_lift[color]))
        lines.append(";".join(fields_out))
    path.write_text("\n".join(lines), encoding="utf-8")
