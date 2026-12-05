"""The draft probes that price the colours (d10, d11): the pod-relative reward,
the drafters and games they keep, the build-method effects, and the sentence
comparing two colour orders."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from draft_probes import d10_rewardcolour as d10
from draft_probes import d11_winratecolour as d11
from draft_probes.probe_lib import colours_best_first

from draft.domain.draft_geometry import Drafter

COLOURS = {"white": frozenset("W"), "azorius": frozenset("WU"), "relic": frozenset()}


def test_the_colours_are_ranked_best_first():
    assert colours_best_first([0.1, -0.4, 0.0, -0.2, 0.3]) == ["G", "W", "B", "R", "U"]


def test_identical_orders_are_reported_as_one_order():
    order = list("WGBRU")
    assert d11.order_agreement(order, order) == (
        "the games and the reward rank the colours in the same order.")


def test_a_swap_of_the_bottom_two_is_named_with_the_agreed_top():
    assert d11.order_agreement(list("WGBRU"), list("WGBUR")) == (
        "the games and the reward agree on the top 3 colours (W > G > B) and"
        " swap R and U at the bottom.")


def test_a_swap_elsewhere_names_its_places():
    assert d11.order_agreement(list("GRBWU"), list("GWBRU")) == (
        "the games and the reward agree on the top colour (G) and"
        " swap R and W (places 2 and 4).")


def test_any_other_difference_prints_both_orders_of_the_rest():
    assert d11.order_agreement(list("WGBRU"), list("WGRUB")) == (
        "the games and the reward agree on the top 2 colours (W > G) and"
        " order the rest differently: B > R > U in the games, R > U > B in the reward.")
    assert d11.order_agreement(list("WRBUG"), list("GWBRU")) == (
        "the games and the reward order the colours differently:"
        " W > R > B > U > G in the games, G > W > B > R > U in the reward.")


def _drafter(agent: str, score: float) -> d10.ScoredDrafter:
    return d10.ScoredDrafter(agent, score, [1.0, 0, 0, 0, 0], 0.5, 0.0)


def test_each_drafter_is_centred_on_the_mean_of_the_other_drafters_of_its_pod():
    pods = {"a": [_drafter("x", 1.0), _drafter("y", 2.0), _drafter("z", 6.0)],
            "b": [_drafter("x", 9.0)]}
    by_pod = d10.pod_relative(pods)
    assert [[reward for _, reward in pod] for pod in by_pod] == [[-3.0, -1.5, 4.5]]


def test_a_drafter_needs_a_scored_deck_with_enough_graded_cards():
    graders = d10.DeckGraders(COLOURS.__getitem__, {"white": 0.6, "azorius": 0.4}, {"white": 1.0})
    deck = ["white"] * 10 + ["azorius"] * 2 + ["relic"]
    row = graders.score(Drafter("gen4", deck, 1.5))
    assert (row.agent, row.score, row.q, row.v) == ("gen4", 1.5, (6.0 + 0.8) / 12, 1.0)
    assert row.frac == [11 / 12, 1 / 12, 0.0, 0.0, 0.0]
    assert graders.score(Drafter("gen4", deck, None)) is None
    assert graders.score(Drafter("gen4", [], 1.0)) is None
    assert graders.score(Drafter("gen4", ["azorius"] * 12, 1.0)) is None  # no swap values


def test_the_draft_limit_counts_drafts_that_kept_a_drafter(monkeypatch):
    records = [SimpleNamespace(draft_id=f"d{i}", drafters=[Drafter("gen4", ["x"], float(i % 2))])
               for i in range(6)]
    monkeypatch.setattr(d10, "iter_corpus_records", lambda corpus: iter(records))
    graders = SimpleNamespace(
        score=lambda drafter: _drafter(drafter.agent, 1.0) if drafter.deck_score else None)
    assert list(d10.read_pods(None, graders, 2)) == ["d1", "d3"]
    assert list(d10.read_pods(None, graders, 0)) == ["d1", "d3", "d5"]


def test_agents_are_fitted_with_most_drafters_first_ties_by_name_from_a_minimum(monkeypatch):
    monkeypatch.setattr(d10, "MIN_AGENT_DRAFTERS", 2)
    design = SimpleNamespace(agents=["gen4", "gen1", "gen1", "gen4", "gen3", "", "", "gen3",
                                     "gen3"])
    masks = d10.agent_masks(design)
    assert list(masks) == ["gen3", "gen1", "gen4"]
    assert masks["gen1"].tolist() == [False, True, True] + [False] * 6


def test_the_card_tally_splits_a_gold_cards_games_across_its_colours():
    tally = d11.CardTally()
    tally.add(frozenset("W"), 6, 4)
    tally.add(frozenset("WU"), 2, 2)
    tally.add(frozenset(), 9, 1)
    tally.add(frozenset("BRG"), 0, 3)
    out = tally.summary()
    assert out["n_cards"] == 3
    assert out["mean_card_win_rate"]["W"] == 0.55
    assert out["pooled_win_rate"]["W"] == 7 / 12
    assert out["pooled_win_rate"]["U"] == 0.5
    assert out["pooled_win_rate"]["B"] is None  # no wins in black
    assert out["n_per_colour"] == {"W": 2, "U": 1, "B": 1, "R": 1, "G": 1}
    assert out["wg_ur"] == (0.55 + 0.0) / 2 - (0.5 + 0.0) / 2


def _game(method_a: str, method_b: str) -> d11.GameRow:
    return d11.GameRow("SET", method_a, method_b, np.zeros(5), 0.0, 1.0)


def test_build_method_effects_are_signed_by_which_deck_holds_the_first_method():
    rows = [_game("random", "forge-best"), _game("forge-best", "random"), _game("random", "random")]
    M, pairs = d11.method_effects(rows)
    assert pairs == [("forge-best", "random"), ("random", "random")]
    assert M.tolist() == [[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]


def test_the_scan_keeps_every_nth_match_until_the_cap():
    grader = SimpleNamespace(row=lambda m: None if m == 4 else m)
    scan = d11.GameScan(grader, stride=2, max_matches=3)
    scan.read(range(1, 20))
    assert (scan.rows, scan.seen) == ([2, 6, 8], 8)
    uncapped = d11.GameScan(grader, stride=3, max_matches=0)
    uncapped.read(range(1, 11))
    assert (uncapped.rows, uncapped.seen) == ([3, 6, 9], 10)
