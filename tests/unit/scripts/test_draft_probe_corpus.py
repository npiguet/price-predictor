"""d5's corpus probes: the flagged-pick counters, the A1 design, the A2
buckets and contrasts, and the A3 accumulation read from a training log."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from draft_probes import d5_corpus as d5

from draft.domain.draft_geometry import Booster, Drafter, DraftRecord

FLAGGED = {"trap"}


def test_a_pick_counts_as_a_real_choice_and_as_having_an_alternative_only_when_it_was():
    st = d5.PickStats()
    assert st.observe("trap", ["trap", "bear"], FLAGGED) is True
    assert st.observe("bear", ["bear", "elk"], FLAGGED) is False   # nothing flagged on offer
    assert st.observe("trap", ["trap"], FLAGGED) is True           # the last card
    assert st.observe("bear", ["trap", "bear", "trap"], FLAGGED) is False
    assert (st.picks, st.avail, st.took) == (4, 3, 2)
    assert (st.avail_choice, st.took_choice) == (2, 1)
    assert (st.avail_alt, st.took_alt) == (2, 1)
    st.observe_drafter(Counter({"trap": 2, "other": 1}), Counter({"trap": 1}))
    assert (st.taken_total, st.taken_in_deck) == (3, 1)


def test_the_table_builder_reads_each_drafters_neighbours_and_flagged_picks():
    # Two drafters, one pack of two each: seat 0 opens booster 0 and passes it to seat 1.
    drafters = [Drafter("gen4", ["trap", "Plains"], 1.0), Drafter("gen1", ["elk"], 0.0)]
    record = DraftRecord("d0", "r", "t", drafters,
                         [Booster("TST", ["trap", "bear"]), Booster("TST", ["elk", "trap"])])
    builder = d5.TableBuilder(FLAGGED)
    builder.add("run", record)
    rows = {r.seat: r for r in builder.rows}
    assert (rows[0].up_agent, rows[0].down_agent, rows[0].pod_gen4) == ("gen1", "gen1", 1)
    assert (rows[0].n_flagged, rows[1].n_flagged, rows[0].loo) == (2, 0, 1.0)
    assert builder.pick_stats["gen4"].taken_in_deck == 1
    assert builder.pick_stats["gen1"].taken_in_deck == 0


def _row(agent: str, up: str, pod_gen4: int) -> d5.DrafterRow:
    return d5.DrafterRow("run", "d0", 0, agent, 0.0, 0.0, up, "gen1", pod_gen4, 0)


def test_the_design_has_dummies_against_forge_full_and_the_crowding_column():
    rows = [_row("gen4", "gen1", 2), _row("forge-full", "forge-full", 3)]
    X, names = d5.design(rows, d5.Spec(d5.UP, with_own=True))
    assert names == ["up_agent=gen4", "up_agent=gen1", "own=gen4", "own=gen1",
                     "pod_gen4_count"]
    assert X.tolist() == [[1, 0, 1, 1, 0, 2], [1, 0, 0, 0, 0, 3]]
    _, names = d5.design(rows, d5.Spec(d5.UP + d5.DOWN, control_crowding=False))
    assert names[-1] == "down_agent=gen1"


def test_significance_marks_follow_the_normal_quantiles():
    assert [d5.stars(t, 1.0) for t in (3.0, -2.0, 1.7, 1.0)] == ["***", "**", "*", ""]
    assert d5.stars(1.0, 0.0) == ""


def test_flagged_counts_bucket_from_four_up_and_the_top_bucket_sorts_last():
    assert [d5.flagged_bucket(n) for n in (0, 3, 4, 9)] == ["0", "3", "4+", "4+"]
    rows = [d5.DrafterRow("run", f"d{i}", 0, "gen4", 0.0, float(i), "gen1", "gen1", 1, n)
            for i, n in enumerate((5, 1, 0, 1))]
    cells = d5.flagged_cells(rows)
    assert [(c["flagged_drafted"], c["n"]) for c in cells] == [("0", 1), ("1", 2), ("4+", 1)]


def test_a_contrast_is_left_out_when_either_rate_is_undefined():
    none = d5.rate(0, 0)
    per_agent = {a: dict.fromkeys(d5.RATE_KEYS, d5.rate(1, 4)) for a in d5.LABELS}
    per_agent["forge-full"] = dict.fromkeys(d5.RATE_KEYS, none)
    out = d5.contrasts(per_agent)
    assert list(out) == [f"{key}:gen4-gen1" for key in d5.RATE_KEYS]
    assert out["flagged_taken_played:gen4-gen1"]["diff"] == 0.0


def _arr(n: int) -> dict[str, np.ndarray]:
    rounds = np.arange(n, dtype=float)
    return {"round": rounds, "kl_init": rounds * 0.5, "kl_step": np.full(n, 0.5),
            "lr": np.where(rounds < n // 2, 1e-5, 3e-6)}


def test_the_accumulation_reads_kl_at_the_best_round_and_needs_enough_rounds():
    acc = d5.kl_accumulation(_arr(8), {"best_round": 3})
    assert (acc["kl_init_final"], acc["kl_init_at_best"]) == (3.5, 1.5)
    assert acc["kl_init_over_sum_kl_step"] == pytest.approx(3.5 / 4.0)
    assert acc["frac_rounds_after_lr_drop"] == 0.5
    assert d5.kl_accumulation(_arr(8), {})["kl_init_at_best"] is None
    assert d5.kl_accumulation(_arr(d5.MIN_ACCUMULATION_ROUNDS), {}) == {}
