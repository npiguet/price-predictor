"""A ``winnability-labels.txt`` for tests of what reads one."""

from __future__ import annotations

from pathlib import Path

#: The file's header, spelled out: the format a stored file is read back under.
HEADER = (
    "card_name;wins_when_played;wins_when_in_deck;losses_when_played;"
    "losses_when_in_deck;raw_play_score;shrunk_play_score;raw_draw_score;"
    "shrunk_draw_score;raw_played_rate;shrunk_played_rate;raw_cast_lift;"
    "shrunk_cast_lift;raw_color_lift_W;shrunk_color_lift_W;raw_color_lift_U;"
    "shrunk_color_lift_U;raw_color_lift_B;shrunk_color_lift_B;raw_color_lift_R;"
    "shrunk_color_lift_R;raw_color_lift_G;shrunk_color_lift_G"
)


def label_row(name: str) -> str:
    """A card with every label, on 100 games played of 400 in a deck."""
    cells = [name, "60", "200", "40", "200"]
    cells += ["0.50000", "0.40000", "0.30000", "0.24000"]   # play_score/draw
    cells += ["0.60000", "0.55000", "0.10000", "0.08000"]   # played_rate/cast_lift
    for _ in "WUBRG":
        cells += ["0.02000", "0.01500"]
    return ";".join(cells)


def write_label_file(folder: Path, rows: list[str]) -> Path:
    path = folder / "winnability-labels.txt"
    path.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    return path
