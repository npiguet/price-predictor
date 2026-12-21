"""The helpers every probe script shares."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from _lib import corpora, csvio, generated_module, jsonio, markdown, probe_run, stats
from _lib.rates import Rate


class TestOlsCluster:
    def test_matches_the_cr1_sandwich_summed_cluster_by_cluster(self):
        X, y, _ = _heteroscedastic()
        clusters = np.arange(len(y)) % 17
        fit = stats.ols_cluster(X, y, clusters)
        bread = np.linalg.inv(X.T @ X)
        resid = y - X @ fit.beta
        meat = sum(np.outer(X[clusters == g].T @ resid[clusters == g],
                            X[clusters == g].T @ resid[clusters == g]) for g in range(17))
        n, k = X.shape
        cov = bread @ meat @ bread * (17 / 16) * ((n - 1) / (n - k))
        assert np.allclose(fit.se, np.sqrt(np.diag(cov)))

    def test_cluster_mean_se_of_nothing_is_nan(self):
        assert all(np.isnan(stats.cluster_mean_se([], [])))


def test_oof_predict_never_fits_on_the_group_it_predicts():
    # Each group's target is its own constant: a fit that saw the group would
    # predict it exactly, one that did not predicts the other groups' mean.
    groups = np.repeat(np.arange(5), 4)
    X, y = np.zeros((20, 1)), groups.astype(float)
    from sklearn.dummy import DummyRegressor

    pred = stats.oof_predict(DummyRegressor(), X, y, stats.CrossFit(groups))
    assert np.allclose(pred, (y.sum() - 4 * y) / 16)


def test_pairwise_correct_counts_a_tie_as_half():
    assert stats.pairwise_correct([0.2, -0.1, 0.0]).tolist() == [1.0, 0.0, 0.5]


class TestParticipationRatio:
    """``(Σλ)² / Σλ²``."""

    def test_an_even_spectrum_uses_every_dimension(self):
        assert stats.participation_ratio(np.full(8, 0.125)) == pytest.approx(8.0)

    def test_one_dominant_direction_uses_one(self):
        assert stats.participation_ratio(
            np.array([1.0, 0.0, 0.0]),
        ) == pytest.approx(1.0)

    def test_a_known_spectrum(self):
        # (4 + 2 + 1 + 1)² / (16 + 4 + 1 + 1) = 64 / 22.
        assert stats.participation_ratio(
            np.array([4.0, 2.0, 1.0, 1.0]),
        ) == pytest.approx(64 / 22)

    def test_it_reads_the_same_from_shares_as_from_eigenvalues(self):
        eigenvalues = np.array([5.0, 3.0, 2.0])
        assert stats.participation_ratio(eigenvalues) == pytest.approx(
            stats.participation_ratio(eigenvalues / eigenvalues.sum()),
        )


class TestJson:
    def test_non_finite_floats_become_null_and_numpy_unwraps(self, tmp_path):
        path = tmp_path / "out" / "r.json"
        jsonio.write_json(path, {"a": np.float32(np.nan), 2: np.arange(2), "s": {"y", "x"},
                                 "p": Path("q"), "b": np.bool_(True), "i": float("inf")})
        assert json.loads(path.read_text(encoding="utf-8")) == {
            "a": None, "2": [0, 1], "s": ["x", "y"], "p": "q", "b": True, "i": None}

    # What the probe scripts wrote before they went through write_json (D4): a
    # payload of plain values, numpy floats and non-ASCII text.
    PAYLOAD = {"meta": {"corpus": "C:/x", "n": 3, "note": "Lim-Dûl — æther"},
               "models": {"gen4": {"r": np.float64(0.125), "rows": [1, 2.5, None, True]}},
               "keys": {1: "a", 2.5: "b"}}

    def test_its_bytes_are_the_draft_probes_dumps_and_write_text(self, tmp_path):
        old, new = tmp_path / "old.json", tmp_path / "new.json"
        old.write_text(json.dumps(self.PAYLOAD, indent=2), encoding="utf-8")
        jsonio.write_json(new, self.PAYLOAD)
        assert new.read_bytes() == old.read_bytes()

    def test_its_bytes_are_the_encoder_probes_dump(self, tmp_path):
        old, new = tmp_path / "old.json", tmp_path / "new.json"
        with open(old, "w", encoding="utf-8") as f:
            json.dump(self.PAYLOAD, f, indent=1)
        jsonio.write_json(new, self.PAYLOAD, indent=1)
        assert new.read_bytes() == old.read_bytes()

    def test_a_float_default_wrote_the_same_numpy_floats(self, tmp_path):
        payload = {"r2": np.float32(0.25), "rows": {"x": np.float64(1 / 3)}}
        old, new = tmp_path / "old.json", tmp_path / "new.json"
        with open(old, "w") as f:
            json.dump(payload, f, indent=2, default=float)
        jsonio.write_json(new, payload)
        assert new.read_bytes() == old.read_bytes()

    def test_nan_is_the_one_byte_change(self, tmp_path):
        old, new = tmp_path / "old.json", tmp_path / "new.json"
        old.write_text(json.dumps({"slope": float("nan")}, indent=2), encoding="utf-8")
        jsonio.write_json(new, {"slope": float("nan")})
        assert old.read_text(encoding="utf-8").replace("NaN", "null") == new.read_text(
            encoding="utf-8")

    def test_read_json_reads_what_write_json_wrote(self, tmp_path):
        jsonio.write_json(tmp_path / "r.json", {"a": [1, 2.5], "b": "æ"})
        assert jsonio.read_json(tmp_path / "r.json") == {"a": [1, 2.5], "b": "æ"}


ROWS = [{"name": "Lim-Dûl's Vault", "n": 3, "x": 0.1 + 0.2, "flag": True, "none": None},
        {"name": 'a "quoted", line', "n": -1, "x": float("nan"), "flag": False, "none": ""}]


def _old_dict_writer(path: Path, rows, columns, **kwargs) -> None:
    """The writer the scripts each carried before ``csvio.write_csv``."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, **kwargs)
        w.writeheader()
        w.writerows(rows)


class TestCsv:
    def test_first_row_columns_are_the_old_writer_bytes(self, tmp_path):
        _old_dict_writer(tmp_path / "old.csv", ROWS, list(ROWS[0].keys()))
        csvio.write_csv(tmp_path / "new.csv", iter(ROWS))
        assert (tmp_path / "new.csv").read_bytes() == (tmp_path / "old.csv").read_bytes()

    def test_explicit_columns_leave_a_missing_key_empty(self, tmp_path):
        columns = ["n", "name", "absent"]
        rows = [{"n": r["n"], "name": r["name"]} for r in ROWS]
        _old_dict_writer(tmp_path / "old.csv", rows, columns)
        csvio.write_csv(tmp_path / "out" / "new.csv", rows, columns)
        assert ((tmp_path / "out" / "new.csv").read_bytes()
                == (tmp_path / "old.csv").read_bytes())

    def test_extra_keys_raise_unless_ignored(self, tmp_path):
        with pytest.raises(ValueError):
            csvio.write_csv(tmp_path / "r.csv", ROWS, ("name",))
        _old_dict_writer(tmp_path / "old.csv", ROWS, ("name", "n"), extrasaction="ignore")
        csvio.write_csv(tmp_path / "new.csv", ROWS, ("name", "n"), extrasaction="ignore")
        assert (tmp_path / "new.csv").read_bytes() == (tmp_path / "old.csv").read_bytes()

    def test_list_rows_zipped_with_the_header_are_the_old_csv_writer_bytes(self, tmp_path):
        header = ["booster", "card", "logit"]
        lists = [[0, "Island", f"{0.5:.6f}"], [1, "Lim-Dûl", ""]]
        with open(tmp_path / "old.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for row in lists:
                w.writerow(row)
        csvio.write_csv(tmp_path / "new.csv", (dict(zip(header, r)) for r in lists), header)
        assert (tmp_path / "new.csv").read_bytes() == (tmp_path / "old.csv").read_bytes()

    def test_read_csv_reads_the_rows_back_as_text(self, tmp_path):
        csvio.write_csv(tmp_path / "r.csv", ROWS)
        back = csvio.read_csv(tmp_path / "r.csv")
        assert [r["name"] for r in back] == [r["name"] for r in ROWS]
        assert back[0]["flag"] == "True" and back[0]["none"] == ""


class TestMarkdown:
    def test_a_pipe_in_a_cell_is_escaped(self):
        assert markdown.md_table(["a"], [["x | y"]]).splitlines()[-1] == "| x \\| y |"


def _heteroscedastic(n: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = X @ [0.2, 0.7] + rng.normal(size=n) * (1 + np.abs(X[:, 1]))
    return X, y, rng.uniform(0.2, 1.0, size=n)


class TestWls:
    def test_scaling_every_weight_leaves_the_fit_and_its_errors_unchanged(self):
        # A robust SE whose middle term weights residuals by w instead of w² moves
        # with a common rescaling of the weights; the estimator itself does not.
        X, y, w = _heteroscedastic()
        base, scaled = stats.wls(X, y, w), stats.wls(X, y, 10 * w)
        assert np.allclose(base.beta, scaled.beta)
        assert np.allclose(base.se, scaled.se)

    def test_unit_weights_give_the_hc0_ordinary_fit(self):
        X, y, _ = _heteroscedastic()
        fit = stats.wls(X, y)
        resid = y - X @ fit.beta
        bread = np.linalg.inv(X.T @ X)
        hc0 = bread @ (X.T @ (X * resid[:, None] ** 2)) @ bread
        assert np.allclose(fit.se, np.sqrt(np.diag(hc0)))

    def test_non_finite_rows_and_zero_weights_are_dropped(self):
        X, y, w = _heteroscedastic()
        y[0], w[1] = np.nan, 0.0
        assert stats.wls(X, y, w).n == len(y) - 2


def test_spearman_averages_tied_ranks():
    x = np.array([1, 1, 2, 3, 3, 3, 4], dtype=float)
    y = np.array([3, 1, 2, 5, 4, 6, 7], dtype=float)
    x_ranks = [1.5, 1.5, 3, 5, 5, 5, 7]  # tied values share their mean rank
    y_ranks = [3, 1, 2, 5, 4, 6, 7]
    assert stats.spearman(x, y) == pytest.approx(np.corrcoef(x_ranks, y_ranks)[0, 1])


class TestIterMatches:
    LINE = "2026-01-01T00:00:00Z;run;M21;a;b;X|Y;Z;ABA;ABA;61\n"

    def test_reads_gzip_and_skips_malformed_and_truncated_lines(self, tmp_path):
        path = tmp_path / "m.txt.gz"
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(self.LINE + "too;few;fields\n" + self.LINE + self.LINE[:-12])
        matches = list(corpora.iter_matches(path))
        assert len(matches) == 2
        assert matches[0].deck_a.cards == ("X", "Y")
        assert corpora.decided_winner(matches[0]) is corpora.Side.A

    def test_limit_stops_early(self, tmp_path):
        path = tmp_path / "m.txt"
        path.write_text(self.LINE * 5, encoding="utf-8")
        assert len(list(corpora.iter_matches(path, limit=3))) == 3


def test_card_column_finds_the_name_column_and_skips_blank_cells(tmp_path):
    path = tmp_path / "hints.csv"
    path.write_text("card_name,score\nShock,0.5\nOpt,\n", encoding="utf-8")
    assert corpora.card_column(path, "score", sign=-1.0) == {"Shock": -0.5}
    assert corpora.card_column(path, "missing") == {}


class TestProbeRun:
    def test_the_inputs_are_every_path_argument_single_or_listed_but_the_run_directory(self):
        args = argparse.Namespace(
            cards_path=Path("cards"), match_files=[Path("a.txt"), Path("b.txt")],
            runs=[("name", Path("c.jsonl"), Path("c.log"))],
            out_dir=Path("run"), smoke=True, label="x", optional=None)

        assert list(probe_run.path_arguments(args)) == [
            Path("cards"), Path("a.txt"), Path("b.txt"), Path("c.jsonl"), Path("c.log")]

    def test_a_run_records_its_command_and_inputs_in_the_run_directory(self, tmp_path,
                                                                        monkeypatch):
        cards = tmp_path / "cards"
        args = argparse.Namespace(cards_path=cards, out_dir=tmp_path / "run")
        monkeypatch.setattr("sys.argv", ["probe.py", "--cards-path", str(cards)])

        assert probe_run.run_probe(args, lambda: 0, "scripts/probe.py") == 0

        manifest = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "finished"
        assert "probe.py" in manifest["commands"][0]
        assert len(manifest["inputs"]) == 1 and manifest["inputs"][0].endswith("cards")


def test_a_generated_module_is_its_docstring_then_each_tuple_with_its_comments():
    text = generated_module.render_module("Lists: generated.\n\nMore.", [
        generated_module.TupleConstant("A", "tuple[str, ...]", ['"x"', '"y"'], comment="The a."),
        generated_module.TupleConstant("B", "tuple[str, ...]", ['"z"'], notes=["why"]),
    ])

    assert text.splitlines() == [
        '"""Lists: generated.', "", "More.", '"""',
        "", "#: The a.", "A: tuple[str, ...] = (", '    "x",', '    "y",', ")",
        "", "B: tuple[str, ...] = (", '    "z",  # why', ")",
    ]
    assert text.endswith(")\n")


# The arithmetic the scripts carried before it moved into ``_lib.stats`` (Q10),
# kept here so each helper is checked against it with ``==``.

def _old_t4_t(m, se) -> float:
    """t4's t: the mean over its standard error, NaN where that is zero or not finite."""
    if not (se and np.isfinite(se)):
        return float("nan")
    return m / se if se > 0 else float("nan")


def _old_t4_p(t, n) -> float:
    """t4's two-sided p of ``t`` on ``n - 1`` degrees of freedom."""
    from scipy import stats as scipy_stats

    if n > 1 and np.isfinite(t):
        return float(2 * scipy_stats.t.sf(abs(t), n - 1))
    return float("nan")


def _old_t4_summarize(xs) -> dict:
    m, se, n = stats.mean_se(xs)
    t = _old_t4_t(m, se)
    p = _old_t4_p(t, n)
    return {"mean": m, "se": se, "n": n, "t": t, "p": p}


def _same(a, b) -> bool:
    """Equal, NaN equal to NaN."""
    return a == b or (a != a and b != b)


def _samples():
    rng = np.random.default_rng(7)
    yield from ([], [1.5], [2.0, 2.0, 2.0], [0.1, np.nan, None, 0.4],
                [-1e-3, 2e-3], list(rng.normal(size=40)), list(rng.normal(0.3, 2, size=7)))


class TestSummary:
    @pytest.mark.parametrize("values", list(_samples()))
    def test_it_is_t4s_summarize(self, values):
        new, old = stats.Summary.of(values).as_dict(), _old_t4_summarize(values)
        assert list(new) == list(old)
        assert all(_same(new[k], old[k]) for k in old)

    @pytest.mark.parametrize("values", list(_samples()))
    def test_its_t_is_t3s_hand_written_ratio(self, values):
        m, se, _ = stats.mean_se(values)
        assert _same(stats.Summary.of(values).t, m / se if se else float("nan"))


def test_pearson_n_is_t2_analyzes_pair():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=60), rng.normal(size=60)
    x[[3, 9]] = np.nan
    y[20] = np.inf
    assert stats.pearson_n(x, y) == (stats.pearson(x, y), len(stats.finite_pair(x, y)[0]))
    assert stats.pearson_n(x, y)[1] == 57


def test_spearman_brown_is_both_old_copies():
    for r in np.random.default_rng(5).uniform(-0.99, 1, size=50):
        r = float(r)
        assert stats.spearman_brown(r) == 2 * r / (1 + r) == 2.0 * r / (1.0 + r)
    assert np.isnan(stats.spearman_brown(-1.0)) and np.isnan(stats.spearman_brown(np.nan))


class TestWeighted:
    rng = np.random.default_rng(11)
    x = rng.normal(size=200)
    w = rng.uniform(0.1, 3.0, size=200)

    def test_weighted_mean_is_l_analyzes_wmean(self):
        x, w = self.x.copy(), self.w.copy()
        x[5], w[7] = np.nan, np.inf
        ok = np.isfinite(x) & np.isfinite(w)
        assert stats.weighted_mean(x, w) == float(np.average(x[ok], weights=w[ok]))
        assert np.isnan(stats.weighted_mean([np.nan], [1.0]))

    def test_weighted_var_is_s_r18s(self):
        old = float(np.average((self.x - np.average(self.x, weights=self.w)) ** 2,
                               weights=self.w))
        assert stats.weighted_var(self.x, self.w) == old

    def test_weighted_rms_is_the_inline_root_mean_square(self):
        assert stats.weighted_rms(self.x, self.w) == float(
            np.sqrt(np.average(self.x ** 2, weights=self.w)))


def test_logistic_irls_recovers_the_link_it_was_drawn_from():
    rng = np.random.default_rng(2)
    z = rng.normal(size=4000)
    y = (rng.uniform(size=4000) < stats.sigmoid(0.5 + 1.5 * z)).astype(float)
    a, b = stats.logistic_irls(np.column_stack([np.ones_like(z), z]), y, lam=1e-6)
    assert a == pytest.approx(0.5, abs=0.15) and b == pytest.approx(1.5, abs=0.15)


def _old_r1b_first_unused(order, pool_idx, used):
    """r1b's inner scan: the first position in ``order`` whose pool row is unused."""
    return next((j for j in order if int(pool_idx[j]) not in used), None)


def _old_r1b_matching(stats_rows, multi_s, pool_idx, pool_feats):
    used, matched = set(), []
    for i in (i for i in multi_s if np.isfinite(stats_rows[i]).all()):
        f = stats_rows[i]
        d = np.abs(pool_feats - f).sum(axis=1)
        j = _old_r1b_first_unused(np.argsort(d), pool_idx, used)
        if j is not None:
            used.add(int(pool_idx[j]))
            matched.append((i, int(pool_idx[j]), float(d[j])))
    return matched


def _old_r2c_matching(validation_feats, validation_idx, tp_feat, training_pool):
    used, pairs = set(), []
    for vi, f in zip(validation_idx, validation_feats):
        d = (np.abs(tp_feat - f) * np.array([1.0, 3.0, 1.0])).sum(axis=1)
        for k in np.argsort(d):
            ti = int(training_pool[k])
            if ti not in used:
                used.add(ti)
                pairs.append((int(vi), ti, float(d[k])))
                break
    return pairs


class TestMatchWithoutReplacement:
    def test_it_is_r1bs_matching(self):
        rng = np.random.default_rng(4)
        rows = rng.integers(0, 4, size=(80, 3)).astype(float)   # many ties
        rows[[5, 17], 1] = np.nan
        multi_s = [1, 5, 9, 17, 30, 31, 32, 40]
        pool_idx = np.array([i for i in range(41, 80) if i % 3])
        queries = [i for i in multi_s if np.isfinite(rows[i]).all()]
        new = [(queries[q], int(pool_idx[j]), d) for q, j, d in
               stats.match_without_replacement(rows[queries], rows[pool_idx])]
        assert new == _old_r1b_matching(rows, multi_s, pool_idx, rows[pool_idx])

    def test_it_is_r2cs_matching_until_the_pool_runs_out(self):
        rng = np.random.default_rng(6)
        feats = np.column_stack([np.log1p(rng.integers(0, 50, size=30).astype(float)),
                                 rng.integers(2, 5, size=30), rng.integers(3, 9, size=30)])
        validation_idx, training_pool = np.arange(0, 18), np.arange(18, 30)
        new = [(int(validation_idx[q]), int(training_pool[k]), d) for q, k, d in
               stats.match_without_replacement(feats[validation_idx], feats[training_pool],
                                               np.array([1.0, 3.0, 1.0]))]
        assert new == _old_r2c_matching(feats[validation_idx], validation_idx,
                                        feats[training_pool], training_pool)
        assert len(new) == len(training_pool)


# The percentages the draft analysers formatted by hand before ``Rate`` (Q52).
_COUNTS = [(h, n) for n in (0, 1, 3, 7, 40, 999) for h in range(0, n + 1, max(1, n // 6))]


class TestRate:
    def test_add_counts_a_hit_or_a_miss_and_batches(self):
        r = Rate()
        r.add(True)
        r.add(False)
        r.add(3, 5)
        assert (r.hits, r.total) == (4, 7) and isinstance(r.hits, int)
        assert Rate(1, 2) + Rate(3, 4) == Rate(4, 6)

    @pytest.mark.parametrize(("hits", "total"), _COUNTS)
    def test_it_formats_as_each_analyser_did(self, hits, total):
        r = Rate(hits, total)
        # analyze_lane_discipline.pct
        assert r.percent(sign=" %") == (f"{100 * hits / total:.1f} %" if total else "-")
        # analyze_draft_lanes._pct and its off-lane cells
        assert r.percent("5.1f", missing="    -") == (
            f"{100 * hits / total:5.1f}%" if total else "    -")
        assert r.percent("4.1f", missing="   - ") == (
            f"{100 * hits / total:4.1f}%" if total else "   - ")
        # analyze_winrates.rate_cell's rate, and its best-of table
        if total:
            assert r.percent(">6.1f") == f"{100 * hits / total:>6.1f}%"
        assert f"{r.pct():>7.1f}" == f"{100 * hits / max(total, 1):>7.1f}"
        # analyze_pick_quality: 0 before any trial
        assert f"{r.pct():9.1f}" == f"{(100 * hits / total if total else 0):9.1f}"


def test_matched_deficit_weights_each_qualifying_cell_by_its_smaller_side():
    cell = np.array([0] * 7 + [1] * 7 + [2] * 3)
    is_class = np.array([1, 1, 0, 0, 0, 0, 0] * 2 + [1, 0, 0], bool)
    values = np.array([3.0, 3.0, 1, 1, 1, 1, 1, 5.0, 5.0, 1, 1, 1, 1, 1, 9.0, 0, 0])
    assert stats.matched_deficit(stats.Matching(cell, is_class), values) == (3.0, 2)  # not cell 2
    assert stats.matched_deficit(stats.Matching(cell, is_class, min_class=3), values)[1] == 0
