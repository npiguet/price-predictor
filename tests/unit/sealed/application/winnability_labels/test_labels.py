"""The arithmetic of a card's winnability labels, and the file they are written to."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from price_predictor.domain.value_objects import WUBRG
from sealed.application.winnability_labels._counters import CardCounters
from sealed.application.winnability_labels._labels import WinnabilityLabels, winnability_labels
from sealed.application.winnability_labels._snapshot import write_snapshot

# Per-color counter lists on CardCounters are indexed by WUBRG position.
_CI: dict[str, int] = {c: i for i, c in enumerate(WUBRG)}


# ── Label arithmetic ─────────────────────────────────────────────────


@dataclass(frozen=True)
class CounterSpec:
    """The counter values ``_make_counter`` sets; everything else stays zero."""

    wp: int = 0
    lp: int = 0
    wd: int = 0
    ld: int = 0
    wp_play: int = 0
    lp_play: int = 0
    wd_play: int = 0
    ld_play: int = 0
    color_in_deck: dict[str, int] | None = None
    color_played: dict[str, int] | None = None
    color_loss_in_deck: dict[str, int] | None = None
    color_loss_played: dict[str, int] | None = None


def _make_counter(spec: CounterSpec) -> CardCounters:
    c = CardCounters()
    c.wins_when_played = spec.wp
    c.losses_when_played = spec.lp
    c.wins_when_in_deck = spec.wd
    c.losses_when_in_deck = spec.ld
    c.wins_when_played_played_first = spec.wp_play
    c.losses_when_played_played_first = spec.lp_play
    c.wins_when_in_deck_played_first = spec.wd_play
    c.losses_when_in_deck_played_first = spec.ld_play
    for letter_map, slots in (
        (spec.color_in_deck, c.wins_when_in_deck_with),
        (spec.color_played, c.wins_when_played_with),
        (spec.color_loss_in_deck, c.losses_when_in_deck_with),
        (spec.color_loss_played, c.losses_when_played_with),
    ):
        for letter, value in (letter_map or {}).items():
            slots[_CI[letter]] = value
    return c


class TestWinnabilityLabels:
    def test_play_score_raw_and_shrunk_with_k_zero_match(self):
        # 4 in-deck played-first games: 3 wins (all played), 1 loss (played).
        counters = _make_counter(CounterSpec(
            wp=3, lp=1, wd=3, ld=1,
            wp_play=3, lp_play=1, wd_play=3, ld_play=1,
        ))
        lbl = winnability_labels("X", counters, 0.0)
        # raw_play_score = (3 - 1) / (3 + 1) = 0.5
        assert lbl.raw_play_score == pytest.approx(0.5)
        # k=0 → shrunk == raw.
        assert lbl.shrunk_play_score == pytest.approx(0.5)

    def test_play_score_shrinkage_pulls_toward_zero(self):
        counters = _make_counter(CounterSpec(
            wp=2, lp=0, wd=2, ld=0,
            wp_play=2, lp_play=0, wd_play=2, ld_play=0,
        ))
        lbl = winnability_labels("X", counters, 20.0)
        # raw = 2/2 = 1.0; shrunk = 2 / (2 + 20) ≈ 0.0909
        assert lbl.raw_play_score == pytest.approx(1.0)
        assert lbl.shrunk_play_score == pytest.approx(2.0 / 22.0)

    def test_zero_played_first_denominator_yields_none(self):
        # Card never observed on the play.
        counters = _make_counter(CounterSpec(
            wp=2, lp=1, wd=2, ld=1,
            wp_play=0, lp_play=0, wd_play=0, ld_play=0,
        ))
        lbl = winnability_labels("X", counters, 20.0)
        assert lbl.raw_play_score is None
        assert lbl.shrunk_play_score is None
        # draw_score cell should be populated from the drew-first subset.
        assert lbl.raw_draw_score is not None

    def test_played_rate_always_present_when_card_kept(self):
        counters = _make_counter(CounterSpec(wp=1, lp=0, wd=2, ld=2))
        lbl = winnability_labels("X", counters, 0.0)
        # raw_played_rate = 1 / 4 = 0.25
        assert lbl.raw_played_rate == pytest.approx(0.25)
        assert lbl.shrunk_played_rate == pytest.approx(0.25)

    def test_cast_lift_empty_when_never_played(self):
        # Card is in deck 4 times but never played.
        counters = _make_counter(CounterSpec(wp=0, lp=0, wd=2, ld=2))
        lbl = winnability_labels("X", counters, 0.0)
        assert lbl.raw_cast_lift is None

    def test_cast_lift_empty_when_always_played(self):
        # Card is in deck and played every time.
        counters = _make_counter(CounterSpec(wp=2, lp=2, wd=2, ld=2))
        lbl = winnability_labels("X", counters, 0.0)
        assert lbl.raw_cast_lift is None

    def test_color_lift_empty_when_no_observations_with_color(self):
        # Card in deck once with color R and never with W.
        counters = _make_counter(CounterSpec(
            wp=1, lp=0, wd=1, ld=0,
            color_in_deck={"R": 1}, color_played={"R": 1},
        ))
        lbl = winnability_labels("X", counters, 0.0)
        assert lbl.raw_color_lift["R"] is not None
        assert lbl.raw_color_lift["W"] is None


# ── winnability-labels.txt writer ───────────────────────────────────────


def _label(name: str, **overrides) -> WinnabilityLabels:
    base = dict(
        card_name=name,
        counters=CardCounters(),
        raw_play_score=0.5, shrunk_play_score=0.5,
        raw_draw_score=0.4, shrunk_draw_score=0.4,
        raw_played_rate=0.6, shrunk_played_rate=0.6,
        raw_cast_lift=0.1, shrunk_cast_lift=0.1,
        raw_color_lift={c: 0.0 for c in WUBRG},
        shrunk_color_lift={c: 0.0 for c in WUBRG},
    )
    base.update(overrides)
    return WinnabilityLabels(**base)


class TestWriteSnapshot:
    def test_header_matches_fr013a(self, tmp_path: Path):
        labels = [_label("X")]
        path = tmp_path / "winnability-labels.txt"
        write_snapshot(labels, path)
        first = path.read_text(encoding="utf-8").splitlines()[0]
        assert first == (
            "card_name;wins_when_played;wins_when_in_deck;"
            "losses_when_played;losses_when_in_deck;"
            "raw_play_score;shrunk_play_score;"
            "raw_draw_score;shrunk_draw_score;"
            "raw_played_rate;shrunk_played_rate;"
            "raw_cast_lift;shrunk_cast_lift;"
            "raw_color_lift_W;shrunk_color_lift_W;"
            "raw_color_lift_U;shrunk_color_lift_U;"
            "raw_color_lift_B;shrunk_color_lift_B;"
            "raw_color_lift_R;shrunk_color_lift_R;"
            "raw_color_lift_G;shrunk_color_lift_G"
        )
        # 1 (card_name) + 4 (primary counters) + 9 labels × 2 (raw+shrunk)
        # = 23 columns. (Supporting docs count "24" — typo; spec.md
        # FR-013a's column list adds to 23.)
        assert len(first.split(";")) == 23

    def test_header_is_every_column_the_label_reader_requires(self, tmp_path: Path):
        from price_predictor.application.ridge_probes import LABEL_FILE_COLUMNS

        path = tmp_path / "winnability-labels.txt"
        write_snapshot([_label("X")], path)
        first = path.read_text(encoding="utf-8").splitlines()[0]
        assert first.split(";") == list(LABEL_FILE_COLUMNS)

    def test_row_has_23_fields(self, tmp_path: Path):
        labels = [_label("X")]
        path = tmp_path / "winnability-labels.txt"
        write_snapshot(labels, path)
        rows = path.read_text(encoding="utf-8").splitlines()
        assert len(rows[1].split(";")) == 23

    def test_empty_cells_render_as_empty_string(self, tmp_path: Path):
        no_play = _label(
            "Y",
            raw_play_score=None, shrunk_play_score=None,
            raw_cast_lift=None, shrunk_cast_lift=None,
            raw_color_lift={"W": None, "U": 0.1, "B": None, "R": None, "G": None},
            shrunk_color_lift={"W": None, "U": 0.1, "B": None, "R": None, "G": None},
        )
        path = tmp_path / "winnability-labels.txt"
        write_snapshot([no_play], path)
        row = path.read_text(encoding="utf-8").splitlines()[1].split(";")
        # raw_play_score (idx 5) and shrunk_play_score (idx 6) should be empty.
        assert row[5] == ""
        assert row[6] == ""
        # raw_color_lift_U (idx 15) is non-empty; raw_color_lift_W (idx 13) empty.
        assert row[13] == ""
        assert row[15] == "0.10000"

    def test_sorted_by_shrunk_play_score_desc_with_empties_at_end(
        self, tmp_path: Path,
    ):
        labels = [
            _label("Empty", shrunk_play_score=None),
            _label("Bot", shrunk_play_score=-0.4),
            _label("Top", shrunk_play_score=0.9),
            _label("Mid", shrunk_play_score=0.5),
        ]
        path = tmp_path / "winnability-labels.txt"
        write_snapshot(labels, path)
        rows = path.read_text(encoding="utf-8").splitlines()
        assert rows[1].startswith("Top;")
        assert rows[2].startswith("Mid;")
        assert rows[3].startswith("Bot;")
        assert rows[4].startswith("Empty;")
