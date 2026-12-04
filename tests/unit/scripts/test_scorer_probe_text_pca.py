"""make_text_pca's pieces: the PCA fit, the coordinates of chosen cards, and
the label tables it prints and saves."""

from __future__ import annotations

import numpy as np
from scorer_probes import make_text_pca as tp
from scorer_probes.card_store import FC


def _files(tmp_path, n=12, pooled_vector_dim=6):
    rng = np.random.default_rng(0)
    files = []
    for i in range(n):
        path = tmp_path / f"card_{i}.npz"
        np.savez(path, embedding=np.concatenate([rng.normal(size=pooled_vector_dim), np.zeros(FC)]))
        files.append(str(path))
    return files


def test_the_fit_saves_the_text_block_pca(tmp_path, capsys):
    files = _files(tmp_path)
    pca = tp.fit_pca(files, tmp_path)
    saved = np.load(tmp_path / tp.PCA_NAME)
    assert pca.X.shape == (12, 6) and saved["components"].shape == (6, 6)
    assert np.isclose(saved["explained"].sum(), 1.0)
    assert "90% of variance in" in capsys.readouterr().out


def test_coordinates_centre_and_rotate_the_chosen_rows(tmp_path):
    pca = tp.fit_pca(_files(tmp_path), tmp_path)
    p = pca.coordinates([0, 3])
    assert np.allclose(p @ pca.components, pca.X[[0, 3]] - pca.mean, atol=1e-5)


def test_the_label_tables_read_the_pc_columns():
    rng = np.random.default_rng(1)
    P = rng.normal(size=(40, 40))
    Y = np.column_stack([P[:, 0], -P[:, 1], rng.normal(size=(40, 7))])
    table = tp.r2_table(P, Y)
    assert set(table) == {*tp.MAIN, "color_lift_avg"}
    assert np.isclose(table["shrunk_score_play"][0], 1.0)
    assert len(table["color_lift_avg"]) == len(tp.KS)
    corr = tp.pc_correlations(P, Y)
    assert np.isclose(corr["PC1"]["shrunk_score_play"], 1.0)
    assert np.isclose(corr["PC2"]["shrunk_score_draw"], -1.0)
