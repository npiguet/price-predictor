"""The pieces the encoder's axis-structure probes (``s_*``) are built from
(scripts review Q46): s_r5's allied/enemy split, s_r17's divergence and pull
rows, s_r17b's controlled regression row, s_r8's matched deficit of a class."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from tests.unit.scripts.conftest import SCRIPTS


@pytest.fixture
def encoder_probes(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS / "encoder_probes"))
    return importlib.import_module


def _allied_enemy_by_loop(S, mat, own, mono):
    """The per-card loop s_r5 split the cells with before it was vectorised."""
    M = np.where(~own, mat, np.nan)[mono]
    M = M - np.nanmean(M, 1, keepdims=True)
    M = M - np.nanmean(M, 0, keepdims=True)
    ocol = np.argmax(own[mono], 1)
    a_vals, e_vals = [], []
    for r in range(M.shape[0]):
        src = S.COLORS[ocol[r]]
        for k, c in enumerate(S.COLORS):
            v = M[r, k]
            if not np.isfinite(v):
                continue
            pair = frozenset((src, c))
            if pair in S.ALLIED:
                a_vals.append(v)
            elif pair in S.ENEMY:
                e_vals.append(v)
    a, e = np.array(a_vals), np.array(e_vals)
    diff = a.mean() - e.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + e.var(ddof=1) / len(e))
    return len(a), len(e), a.mean(), e.mean(), diff, se


def test_pair_relation_has_two_allies_and_two_enemies_per_colour(encoder_probes):
    s_r5 = encoder_probes("s_r5")
    rel = s_r5.PAIR_RELATION
    assert (rel == rel.T).all()
    assert (np.diag(rel) == 0).all()
    assert ((rel == 1).sum(1) == 2).all()
    assert ((rel == -1).sum(1) == 2).all()
    assert rel[0, 1] == 1 and rel[0, 2] == -1        # W-U allied, W-B enemy


def test_allied_enemy_reads_the_cells_as_the_per_card_loop_did(encoder_probes):
    S = encoder_probes("s_common")
    s_r5 = encoder_probes("s_r5")
    rng = np.random.default_rng(3)
    n = 400
    own = rng.random((n, 5)) < 0.3
    own[np.arange(0, n, 4)] = False
    own[np.arange(0, n, 4), rng.integers(0, 5, n // 4)] = True   # a mono-colour card in four
    mat = rng.normal(size=(n, 5))
    mat[rng.random((n, 5)) < 0.1] = np.nan
    mono = own.sum(1) == 1

    got = s_r5.allied_enemy(mat, own, mono)
    want = _allied_enemy_by_loop(S, mat, own, mono)

    assert [float(x) for x in got] == [float(x) for x in want]


def _head_residual(s_r17, n, rng):
    y = rng.normal(size=n)
    return s_r17.LabelResidual("play_score", y, np.ones(n), np.ones(n, bool),
                              rng.normal(size=n), rng.normal(size=n))


def test_divergence_row_needs_enough_rows_and_feature_cards(encoder_probes):
    s_r17 = encoder_probes("s_r17")
    rng = np.random.default_rng(0)
    n = 120
    r = _head_residual(s_r17, n, rng)
    scope = s_r17.Scope("fidelity/all", r.fidelity, np.ones(n, bool))
    base = np.column_stack([np.ones(n), rng.normal(size=n)])
    few = np.zeros(n, bool)
    few[: s_r17.MIN_FIT_FEATURE_CARDS - 1] = True
    enough = np.zeros(n, bool)
    enough[: s_r17.MIN_FIT_FEATURE_CARDS] = True

    assert s_r17.divergence_row(r, scope, ("thin", few), base) is None
    row = s_r17.divergence_row(r, scope, ("flag", enough), base)
    assert row["label"] == "play_score" and row["fit"] == "fidelity/all"
    assert row["feature"] == "flag" and row["n"] == s_r17.MIN_FIT_FEATURE_CARDS

    validation_only = s_r17.Scope("honest/validation", r.honest,
                                  np.arange(n) < s_r17.MIN_FIT_ROWS - 1)
    assert s_r17.divergence_row(r, validation_only, ("flag", enough), base) is None


def test_tested_features_keeps_features_enough_labelled_cards_carry(encoder_probes):
    s_r17 = encoder_probes("s_r17")
    n = 100
    r = _head_residual(s_r17, n, np.random.default_rng(1))
    some = np.arange(n) < s_r17.MIN_FEATURE_CARDS
    thin = np.arange(n) < s_r17.MIN_FEATURE_CARDS - 1

    names = [name for name, _ in s_r17.tested_features(r, {"some": some, "thin": thin})]

    assert names == ["some"]


def test_controlled_row_ends_with_the_r2_gain_only_when_asked(encoder_probes):
    s_r17b = encoder_probes("s_r17b")
    rng = np.random.default_rng(2)
    n = 200
    y = rng.normal(size=n)
    hn = s_r17b.LabelNeighbourhood("play_score", y, np.ones(n), np.ones(n, bool),
                                  y + rng.normal(size=n))
    fit = s_r17b.Fit("fidelity/all", 2 * y + rng.normal(size=n), np.ones(n, bool))
    every = ("all cards", np.ones(n, bool))

    with_gain = s_r17b.controlled_row(hn, fit, every, s_r17b.Controlled("big", r2_gain=True))
    without = s_r17b.controlled_row(hn, fit, every, s_r17b.Controlled("big", r2_gain=False))
    thin = s_r17b.controlled_row(hn, fit, ("few", np.arange(n) < s_r17b.MIN_ROWS - 1),
                                 s_r17b.Controlled("big", r2_gain=True))

    assert with_gain[:4] == ["play_score", "fidelity/all", "all cards", n]
    assert with_gain[:-1] == without
    assert float(with_gain[-1]) == pytest.approx(float(with_gain[-2]) - float(with_gain[-3]),
                                                 abs=2e-4)
    assert thin is None


def test_hostile_classes_deficit_is_the_matched_deficit_over_their_cells(encoder_probes):
    s_r8 = encoder_probes("s_r8")
    cell = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    members = np.array([1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0], bool)
    values = np.array([0.0, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3])
    hc = s_r8.HostileClasses({"c": members}, cell, {"c": np.ones(2)})

    deficit, n_cells = hc.deficit(members, values)

    assert (deficit, n_cells) == (-1.0, 2)
