"""The label-side aggregate of the encoder probes: the mediation table's
column layout (``mediation_table``) and ``l_mediation``'s one pass over a
cards-played corpus."""

from __future__ import annotations

import importlib
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest

from tests.unit.scripts.conftest import SCRIPTS

TABLE = pd.DataFrame({"card_name": ["Bear", "Bolt", "Wall"],
                      "pips_total": [1.0, 1.0, 2.0], "n_colors": [1, 1, 2]})
# ts;run;set;method_A;method_B;played_A;played_B;not_played_A;not_played_B;winner;starter
GAMES = [
    "t;r;M10;forge-best;forge-best;Bear|Bolt;Wall;;Bear;A;A",
    "t;r;M10;forge-3sub;random;Bear;Ghost;Wall;;B;A",
    "t;r;ZEN;forge-3sub;forge-3sub;;Bear;Bolt;Ghost;A;B",
]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS / "encoder_probes"))
    return importlib.import_module("mediation_table"), importlib.import_module("l_mediation")


def test_a_stratum_names_its_four_counter_columns(modules):
    mt, _ = modules
    assert mt.ALL_GAMES.column("wins", "played") == "wins_when_played"
    assert mt.PLAY_GAMES.column("losses", "in_deck") == "losses_in_deck_play"
    assert mt.Stratum("h0_", "_play").column("wins", "in_deck") == "h0_wins_in_deck_play"
    assert mt.Stratum("gl2_").on_the_play == mt.Stratum("gl2_", "_play")


def test_stratum_scores_and_draw_score(modules):
    mt, _ = modules
    df = pd.DataFrame({"h0_wins_played": [3], "h0_losses_played": [1],
                       "h0_wins_in_deck": [5], "h0_losses_in_deck": [3],
                       "h0_wins_played_play": [2], "h0_losses_played_play": [0],
                       "h0_wins_in_deck_play": [2], "h0_losses_in_deck_play": [2]})
    n, score, played_rate = mt.stratum_scores(df, mt.Stratum("h0_"))
    assert (n[0], score[0], played_rate[0]) == (8, 2 / 8, 4 / 8)
    assert mt.draw_score(df, mt.Stratum("h0_"))[0] == pytest.approx((1 - 1) / (3 + 1))


@pytest.fixture
def aggregate(modules, tmp_path):
    _, lm = modules
    corpus = tmp_path / "cards-played.txt"
    corpus.write_text("\n".join(GAMES) + "\n", encoding="utf-8")
    agg = lm.aggregate(Namespace(corpus=corpus, limit=0), TABLE, 0.0)
    df = lm.counter_frame(agg)
    lm.add_mediation_columns(df)
    return lm, agg, df.set_index("card_name")


def test_every_game_counts_each_side_once(aggregate):
    lm, agg, df = aggregate
    assert list(df.index) == ["Bear", "Bolt", "Wall", "Ghost"]
    assert df.loc["Bear", ["wins_when_in_deck", "losses_when_in_deck"]].tolist() == [1, 3]
    assert df.loc["Bear", ["wins_when_played", "losses_when_played"]].tolist() == [1, 2]
    assert df.loc["Bolt", "score_overall"] == pytest.approx((1 - 0) / 2)
    assert agg.totals.n_games == 3
    assert lm.unknown_names(agg) == {"Ghost": 2}


def test_strata_split_by_matchup_and_by_who_started(aggregate):
    _, _, df = aggregate
    # only game 1 is the forge-best mirror; games 1 and 3 are a forge method against itself
    assert df["fb_wins_in_deck"].sum() + df["fb_losses_in_deck"].sum() == 4
    assert df["ff_wins_in_deck"].sum() + df["ff_losses_in_deck"].sum() == 7
    # Bear's side started all three games and won only the first
    assert df.loc["Bear", ["wins_in_deck_play", "losses_in_deck_play"]].tolist() == [1, 2]


def test_split_halves_alternate_over_each_cards_own_appearances(aggregate):
    _, _, df = aggregate
    halves = [df.loc["Bear", f"h{h}_wins_in_deck"] + df.loc["Bear", f"h{h}_losses_in_deck"]
              for h in (0, 1)]
    assert halves == [2, 2]


def test_a_malformed_line_stops_the_pass(modules, tmp_path):
    _, lm = modules
    corpus = tmp_path / "cards-played.txt"
    corpus.write_text(GAMES[0] + "\nonly;three;fields\n", encoding="utf-8")
    with pytest.raises(ValueError, match="11 semicolon-delimited fields"):
        lm.aggregate(Namespace(corpus=corpus, limit=0), TABLE, 0.0)


def test_limit_stops_after_that_many_games(modules, tmp_path):
    _, lm = modules
    corpus = tmp_path / "cards-played.txt"
    corpus.write_text("\n".join(GAMES) + "\n", encoding="utf-8")
    agg = lm.aggregate(Namespace(corpus=corpus, limit=2), TABLE, 0.0)
    assert agg.totals.n_games == 2
    assert np.array_equal(agg.totals.gold[:3], [0.0, 0.0, 1.0])
