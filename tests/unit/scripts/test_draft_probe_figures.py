"""The draft-probe figures read their inputs as the d-scripts write them."""

from __future__ import annotations

import csv

import numpy as np
from draft_probes import d3_exchange as d3
from draft_probes import make_figures as figures


def _lev(pick: int, kl: float | None) -> d3.Leverage:
    return d3.Leverage(1, pick, 10, 2.0, kl, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0)


def _kl(row: d3.Leverage) -> float | None:
    return row.kl_gen1_gen4


def test_the_channel_rows_are_gen4s_blocks_in_pack_order(tmp_path):
    with (tmp_path / "d1_placebo_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "block", "pack", "mean_size", "observed_flip", "placebo_flip"])
        for model in ("gen1", "gen4"):
            for block in ("TAKEN", "PASSED", "POOL"):
                for pack in (3, 2, 1):
                    w.writerow([model, block, pack, 12.4, pack / 10, 0.1 if model == "gen4" else 9])
    labels, observed, placebo = figures._channel_rows(tmp_path)
    assert labels[:2] == ["POOL  pack 1\n(12 cards)", "POOL  pack 2\n(12 cards)"]
    assert labels[-1] == "TAKEN  pack 3\n(12 cards)"
    assert observed == [0.1, 0.2, 0.3] * 3
    assert placebo == [0.1] * 9


def test_leverage_is_averaged_per_pick_within_the_pack():
    leverage = [_lev(2, 1.0), _lev(1, 0.5), _lev(2, 3.0)]
    assert figures._per_pick_means(leverage, _kl) == ([1, 2], [0.5, 2.0])


def test_only_the_generations_a_probe_has_results_for_are_drawn():
    assert figures.drawn_gens({"gen4b": [1], "gen1": [2], "gen3": []}) == ["gen1", "gen4b"]
    assert figures.gen_line_style("gen4b") == "--"
    assert figures.gen_line_style("gen4") == "-"


def test_a_null_in_the_leverage_rows_is_read_as_nan():
    leverage = [_lev(15, None), _lev(14, 0.5), _lev(15, None)]
    picks, means = figures._per_pick_means(leverage, _kl)
    assert picks == [14, 15]
    assert means[0] == 0.5 and np.isnan(means[1])
