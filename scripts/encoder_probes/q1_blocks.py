"""R6 (a) per-block probes, (b) block ablation, (d) block redundancy.

The gen-4 encoder pools with 8 learned queries whose 64-dim outputs are
concatenated in query order (``_MultiQueryAttentionPool.forward``), so the
512-dim pooled card vector is 8 contiguous 64-dim blocks, block ``k`` = dims
``[64k, 64k+64)``. This script asks whether those blocks carry different
information.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_lib as pl  # noqa: E402
from _lib.jsonio import write_json  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from _lib.stats import covariance_eigenvalues, participation_ratio  # noqa: E402

N_BLOCKS = 8
BLOCK = pl.POOLED_VECTOR_DIM // N_BLOCKS  # 64
LABEL_TARGETS = ("play_score", "played_rate", "cast_lift", "color_lift_U")
FEATURE_TARGETS = ("mv", "power", "toughness", "pips_total", "is_creature")


def first_pc_scores(matrix: np.ndarray) -> np.ndarray:
    """Per-card projection onto the block's leading principal component."""
    centred = matrix - matrix.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centred.astype(np.float64), full_matrices=False)
    return centred @ vt[0]


def effective_rank(matrix: np.ndarray) -> float:
    return participation_ratio(covariance_eigenvalues(matrix))


def blocks(emb: np.ndarray) -> list[np.ndarray]:
    return [emb[:, k * BLOCK:(k + 1) * BLOCK] for k in range(N_BLOCKS)]


def _targets(join: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each probed target's values and the rows carrying a usable one."""
    targets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label_name in LABEL_TARGETS:
        y, _, have = pl.label(join, label_name)
        targets[label_name] = (y, have)
    for feat in FEATURE_TARGETS:
        y = pd.to_numeric(join[feat], errors="coerce").to_numpy(float)
        keep = np.isfinite(y)
        if feat in ("power", "toughness"):
            keep &= join["is_creature"].fillna(0).to_numpy(float) > 0
        targets[feat] = (y, keep)
    return targets


def _block_probe_row(emb: np.ndarray, name: str, target: tuple[np.ndarray, np.ndarray],
                     masks: tuple[np.ndarray, np.ndarray]) -> dict:
    """One target's honest val R2 on the whole vector and on each block."""
    y, keep = target
    is_train, is_val = masks
    full = pl.honest_ridge(emb, y, pl.HonestSplit(is_train, is_val, keep))
    row = {"target": name, "n_val": full["n_val"], "full512": full["val_r2"]}
    for k, block in enumerate(blocks(emb)):
        split = pl.HonestSplit(is_train, is_val, keep)
        row[f"b{k}"] = pl.honest_ridge(block, y, split)["val_r2"]
    return row


def _per_block_probes(paths: pl.EncoderPaths, join: pd.DataFrame, emb: np.ndarray,
                      masks: tuple[np.ndarray, np.ndarray]) -> None:
    """(a) per-block ridge, plus the full 512 baseline."""
    rows = []
    for name, target in _targets(join).items():
        row = _block_probe_row(emb, name, target, masks)
        rows.append(row)
        print("block-probe", name, {k: round(v, 3) for k, v in row.items()
                                    if k.startswith(("b", "f"))}, flush=True)
    pd.DataFrame(rows).to_csv(paths.out_dir / "q1_block_probe_r2.csv", index=False)


@dataclass(frozen=True)
class AblationData:
    """What every probe's ablation reads: the embeddings, the join, the val rows
    and the train-split mean each block is replaced by."""

    emb: np.ndarray
    join: pd.DataFrame
    is_val: np.ndarray
    train_mean: np.ndarray


def _ablation_row(data: AblationData, probe_name: str, probe) -> dict:
    """The change in a probe's val R2 when each block in turn is mean-substituted."""
    emb = data.emb
    y, w_all, have = pl.label(data.join, probe.label)
    if probe.space == "logit":
        y = pl.to_logit(y)
    m = data.is_val & have
    base = pl.r_squared(y[m], probe.predict(emb[m]), w_all[m])
    row = {"probe": probe_name, "base_val_r2": base}
    for k in range(N_BLOCKS):
        sl = slice(k * BLOCK, (k + 1) * BLOCK)
        x = emb[m].copy()
        x[:, sl] = data.train_mean[sl]
        row[f"d_b{k}"] = pl.r_squared(y[m], probe.predict(x), w_all[m]) - base
    return row


def _block_ablation(paths: pl.EncoderPaths, join: pd.DataFrame, emb: np.ndarray,
                    masks: tuple[np.ndarray, np.ndarray]) -> None:
    """(b) mean-substitution ablation against the honest probes."""
    is_train, is_val = masks
    ps = pl.load_probes("honest", True, paths.out_dir)
    data = AblationData(emb, join, is_val, emb[is_train].mean(axis=0))
    abl_rows = []
    for probe_name, probe in ps.probes.items():
        abl_rows.append(_ablation_row(data, probe_name, probe))
        print("ablation", probe_name, flush=True)
    pd.DataFrame(abl_rows).to_csv(paths.out_dir / "q1_block_ablation.csv", index=False)


def _redundancy(paths: pl.EncoderPaths, n_cards: int, emb: np.ndarray) -> None:
    """(d) The PC1 correlation matrix is the redundancy ask; a cross-block
    regression of one block's PC1 on another's 64 dims would be overkill."""
    pc_corr = np.corrcoef(np.stack([first_pc_scores(b) for b in blocks(emb)]))
    np.save(paths.out_dir / "q1_pc_corr.npy", pc_corr)
    pd.DataFrame(pc_corr).to_csv(paths.out_dir / "q1_pc_corr.csv", index=False)
    offdiag = np.abs(pc_corr[np.triu_indices(N_BLOCKS, 1)])

    summary = {
        "n_cards": n_cards,
        "pr_whole": effective_rank(emb),
        "block_pr": [effective_rank(b) for b in blocks(emb)],
        "block_mean_norm": [float(np.linalg.norm(b, axis=1).mean()) for b in blocks(emb)],
        "block_mean_dim_sd": [float(b.std(axis=0).mean()) for b in blocks(emb)],
        "pc1_abs_corr_offdiag_mean": float(offdiag.mean()),
        "pc1_abs_corr_offdiag_max": float(offdiag.max()),
    }
    write_json(paths.out_dir / "q1_summary.json", summary)
    print(json.dumps(summary, indent=2))


def main() -> int | None:
    args = pl.probe_parser(__doc__).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    join = pl.load_frame(paths)
    emb = pl.load_embedding_matrix(list(join["name"]), join)
    is_train = (join["split"] == "train").to_numpy()
    is_val = (join["split"] == "val").to_numpy()
    print(f"cards={len(join)} train={is_train.sum()} val={is_val.sum()}", flush=True)
    _per_block_probes(paths, join, emb, (is_train, is_val))
    _block_ablation(paths, join, emb, (is_train, is_val))
    _redundancy(paths, int(len(join)), emb)


if __name__ == "__main__":
    sys.exit(main())
