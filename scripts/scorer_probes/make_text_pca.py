"""PCA of the text block (all but the trailing deterministic features) of every
card embedding in ``--cards-path``.

Writes ``text_pca_512.npz`` (keys: mean, components, explained) into
``--out-dir`` — the input ``t6_mechanism.py`` P1 needs — and
``text_pc_labels.json`` (``make_figures.py``'s PC-labels figure), and prints
the numbers quoted in ``experiments/2026-08-27-scorer-preferences.md``
("Two numbers per card ..."): the variance concentration (PC1 share, top-k
shares, participation ratio) and the meaning of the leading axes (R² of each
encoder training label regressed on the top-k PC coordinates, plus the signed
PC1/PC2 correlations that identify PC1 as the played-rate axis and PC2 as the
winnability axis).
"""

import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib import corpora
from _lib.jsonio import write_json
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import ols, participation_ratio
from scorer_probes.card_store import FC, CardStore

from price_predictor.domain.value_objects import WUBRG

MAIN = ["shrunk_score_play", "shrunk_score_draw", "shrunk_played_rate",
        "shrunk_cast_lift"]
COLOR = [f"shrunk_color_lift_{c}" for c in WUBRG]
KS = [1, 2, 4, 8, 32]


def fit_pca(files: list[str], out_dir: Path):
    """``(X, mean, components)`` of the text blocks, saved to ``text_pca_512.npz``."""
    t = time.time()
    X = np.stack([np.load(f)["embedding"][:-FC] for f in files]).astype(np.float32)
    print(f"loaded in {time.time() - t:.0f}s")

    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    var = S ** 2
    share = var / var.sum()
    print("PC1 share: %.1f%%, top2: %.1f%%, top8: %.1f%%, top32: %.1f%%"
          % (100 * share[0], 100 * share[:2].sum(), 100 * share[:8].sum(),
             100 * share[:32].sum()))
    print("effective rank (participation ratio): %.1f" % participation_ratio(var))
    k90 = int(np.searchsorted(np.cumsum(share), 0.90) + 1)
    k99 = int(np.searchsorted(np.cumsum(share), 0.99) + 1)
    print("90% of variance in", k90, "axes; 99% in", k99)

    np.savez_compressed(out_dir / "text_pca_512.npz", mean=mu, components=Vt, explained=share)
    print("saved", out_dir / "text_pca_512.npz")
    return X, mu, Vt


def label_meaning(args: argparse.Namespace, files: list[str], X: np.ndarray, mu: np.ndarray,
                  Vt: np.ndarray) -> dict:
    """What the leading axes mean: the encoder labels regressed on the top-k PCs."""
    loc = CardStore(args.cards_path).locator
    stems = {Path(f).stem: i for i, f in enumerate(files)}
    keep, rows = [], []
    for name, rec in corpora.load_win_rates(args.win_rates).items():
        p = loc.embedding_path(name)
        i = stems.get(p.stem) if p is not None else None
        vals = [rec.get(k) for k in MAIN + COLOR]
        if i is None or any(v is None for v in vals):
            continue
        keep.append(i)
        rows.append(vals)
    Y = np.array(rows)
    P = (X[np.array(keep)] - mu) @ Vt.T
    print(f"\nlabel regression on top-k PCs ({len(keep)} labeled cards)")

    def r2(k, y):
        return ols(np.column_stack([np.ones(len(y)), P[:, :k]]), y).r2

    table = {}
    print(f"{'label':24s}" + "".join(f"  k={k:<4d}" for k in KS))
    for j, lab in enumerate(MAIN):
        table[lab] = [r2(k, Y[:, j]) for k in KS]
        print(f"{lab:24s}" + "".join(f"  {v:6.2f}" for v in table[lab]))
    table["color_lift_avg"] = [float(np.mean([r2(k, Y[:, len(MAIN) + c])
                                              for c in range(5)])) for k in KS]
    print(f"{'color_lift (avg of 5)':24s}"
          + "".join(f"  {v:6.2f}" for v in table["color_lift_avg"]))
    pc_corr = {}
    for pc in (0, 1):
        cors = [float(np.corrcoef(P[:, pc], Y[:, j])[0, 1]) for j in range(len(MAIN))]
        pc_corr[f"PC{pc + 1}"] = dict(zip(MAIN, cors))
        print(f"PC{pc + 1} corr: " + ", ".join(
            f"{lab.removeprefix('shrunk_')} {c:+.2f}" for lab, c in zip(MAIN, cors)))
    return {"ks": KS, "n_cards": len(keep), "r2": table, "pc_corr": pc_corr}


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards-path", type=Path, required=True,
                    help="Converted cards with their embeddings beside them.")
    ap.add_argument("--win-rates", type=Path, required=True,
                    help="cards-win-rates.txt, the per-card win-rate labels.")
    add_out_dir_argument(ap)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    files = glob.glob(str(args.cards_path / "*" / "*.npz"))
    print(len(files), "npz files")
    X, mu, Vt = fit_pca(files, args.out_dir)
    out = args.out_dir / "text_pc_labels.json"
    write_json(out, label_meaning(args, files, X, mu, Vt), indent=1)
    print("saved", out)


if __name__ == "__main__":
    sys.exit(main())
