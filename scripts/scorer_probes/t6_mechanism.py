"""T6: mechanism probes of the gen-4 sealed Set-Transformer scorer.

T5 showed *which input block* the scorer reads. T6 asks *how the network turns
that input into a scalar* -- how many text directions it actually uses, whether
the SAB stack collapses card identities, whether magnitude survives pooling,
and where the model's scale is anchored (mean-pooling vs sum-pooling).

Five probes, all inference-time, all read-only w.r.t. the repo and Y::

    P1  PC-truncation of the text block. Project every card's text dims
        [0:512] onto the top-k principal components of the text corpus
        (precomputed in ``text_pca_512.npz``), reconstruct, leave the trailing
        32 deterministic dims intact, and rescore. k=0 replaces the text block
        with the PCA mean (no per-card text at all); k=512 is the identity.
        Reported both as score fidelity vs the full model (400 real decks) and
        as *validation* match-prediction accuracy (first N matches of a file that
        postdates the scorer's training cutoff).
        => how many text directions the scorer actually reads.

    P2  SAB over-smoothing. Forward hooks on the 6 SAB layers: per deck, mean
        pairwise cosine similarity between the (non-padding) card
        representations at each depth. Rising toward 1.0 = the stack washes
        out per-card identity. Plus PMA pooling diagnostics: per-seed/per-head
        attention entropy (normalized by log n_cards; 1.0 = uniform = pure
        mean pooling) and per-seed attention mass on lands vs nonland cards.

    P3  LayerNorm magnitude stripping. Scale the SAB-stack output (the input to
        PMA) by alpha and rescore. Near-invariance means the representation's
        magnitude is destroyed at the pooling boundary (PMA's LayerNorm) and
        only direction survives.

    P4  Replication invariance. Score D vs D-repeated-k-times, and k identical
        copies of one card for k in {1,5,10,23}. A pure-mean pooler is exactly
        invariant to replication; any dependence on k means the pooling reads
        something size-like.

    P5  OOD envelope. Where do degenerate decks (truncated, all-land,
        23-copies-of-a-bomb) sit relative to the percentile band of 400 real
        tournament decks?

Deck sample: deck_A of the first 700 lines of
``matches-b07/match-outcomes-gen5-vs-gen4-forge.txt``, deduped by sorted
nonbasic content, first 400 with every nonbasic embedding resolvable. Basics
are dropped throughout (they carry no ``.npz``), exactly as ``probe_lib``
does.

Usage::

    python t6_mechanism.py --smoke          # CPU, 40 decks, k subset, ~2 min
    python t6_mechanism.py                  # full run
    python t6_mechanism.py --probes p1,p3   # subset of probes
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.jsonio import write_json
from _lib.markdown import banner
from _lib.probe_run import add_out_dir_argument, run_probe
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import Preset
from scorer_probes.t6_mechanism_parts import magnitude, ood, replication, smoothing, truncation
from scorer_probes.t6_mechanism_parts.common import SEED, Ctx, DeckSample, load_sample

OUT_NAME = "t6_results.json"

K_GRID = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
K_GRID_SMOKE = [0, 1, 8, 64, 512]
ALL_PROBES = ["p1", "p2", "p3", "p4", "p5"]

SIZES = {
    "device": Preset(None, "cpu"),
    "decks": Preset(400, 40),
    "matches": Preset(2000, 200),
    "batch": Preset(256, 64),
    "ks": Preset(K_GRID, K_GRID_SMOKE),
    "p3_decks": Preset(200, 20),
    "p4_decks": Preset(100, 15),
    "p4_cards": Preset(30, 8),
    "p5_trunc_decks": Preset(50, 10),
    "p5_land_samples": Preset(20, 5),
}


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    pl.add_scorer_arguments(ap)
    pl.add_match_file_argument(ap)
    ap.add_argument("--text-pca", type=Path, required=True,
                    help="text_pca_512.npz, written by make_text_pca.py.")
    add_out_dir_argument(ap)
    ap.add_argument("--smoke", action="store_true",
                    help="CPU, 40 decks, k subset, 200 matches")
    ap.add_argument("--device", default=None, help="cpu | cuda (default: auto)")
    ap.add_argument("--decks", type=int, default=None, help="deck sample size")
    ap.add_argument("--matches", type=int, default=None,
                    help="validation matches for P1b")
    ap.add_argument("--batch", type=int, default=None, help="decks per forward")
    ap.add_argument("--probes", default="all",
                    help="comma-separated subset of p1,p2,p3,p4,p5")
    ap.add_argument("--out", type=Path, default=None,
                    help=f"JSON output path (default: {OUT_NAME} in --out-dir)")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def selected_probes(spec: str) -> list[str]:
    """The probes ``--probes`` names; exits on an unknown one."""
    want = ALL_PROBES if spec == "all" else \
        [p.strip().lower() for p in spec.split(",") if p.strip()]
    bad = [p for p in want if p not in ALL_PROBES]
    if bad:
        raise SystemExit(f"unknown probe(s): {bad}; choose from {ALL_PROBES}")
    return want


def print_model(ctx: Ctx, args: argparse.Namespace) -> None:
    print(f"checkpoint : {args.scorer_checkpoint.name}")
    print(f"d_model={ctx.d_model}  text[0:{ctx.pooled_vector_dim}]  "
          f"det[{ctx.pooled_vector_dim}:{ctx.d_model}]  layers={len(ctx.model.sab_layers)}  "
          f"seeds={ctx.model.pma.seeds.shape[1]}  device={ctx.device}  "
          f"batch={ctx.batch}  smoke={args.smoke}")


def load_validation_matches(ctx: Ctx, match_file: Path, limit: int) -> dict:
    """P1b's validation matches into ``ctx.validation_matches``, reported; their tallies."""
    rows, undecided, malformed = pl.decided_matches(match_file, limit)
    matches, dropped = pl.bank_matches(ctx.bank, rows)
    ctx.validation_matches = pl.MatchIndex.of(matches)
    print(f"validation matches: parsed {len(rows)}, kept {len(matches)} "
          f"({dropped} dropped for missing embeddings, "
          f"{undecided} undecided)")
    return {"parsed": len(rows), "undecided": undecided,
            "malformed": malformed, "dropped_missing": dropped,
            "kept": len(matches)}


def build_meta(args: argparse.Namespace, ctx: Ctx, sample: DeckSample, want: list[str]) -> dict:
    return {
        "checkpoint": str(args.scorer_checkpoint), "match_file": str(args.match_file),
        "pca_file": str(args.text_pca), "device": ctx.device, "seed": SEED,
        "smoke": bool(args.smoke), "batch": ctx.batch,
        "d_model": ctx.d_model, "pooled_vector_dim": ctx.pooled_vector_dim,
        "det_dim": pl.FC,
        "n_sab_layers": len(ctx.model.sab_layers),
        "n_seeds": int(ctx.model.pma.seeds.shape[1]),
        "sample_lines": sample.lines_read, "n_decks": len(sample.decks),
        "decks_dropped": sample.dropped, "n_distinct_cards": len(ctx.bank.emb),
        "n_unembeddable": len(ctx.bank.missing),
        "unembeddable_sample": sorted(ctx.bank.missing)[:20],
        "deck_size_min": int(sample.sizes.min()), "deck_size_max": int(sample.sizes.max()),
        "probes_run": want,
    }


def score_summary(scores) -> dict:
    return {"mean": float(scores.mean()), "std": float(scores.std()),
            "min": float(scores.min()), "max": float(scores.max()),
            "values": scores.tolist()}


def run_probes(ctx: Ctx, sample: DeckSample, args: argparse.Namespace,
               want: list[str]) -> dict:
    """The results of the wanted probes, run in P1..P5 order."""
    jobs = {
        "p1": ("p1_pc_truncation",
               lambda: truncation.probe1(ctx, sample, ctx.validation_matches, args.ks)),
        "p2": ("p2_oversmoothing", lambda: smoothing.probe2(ctx, sample)),
        "p3": ("p3_magnitude", lambda: magnitude.probe3(ctx, sample, args.p3_decks)),
        "p4": ("p4_replication",
               lambda: replication.probe4(ctx, sample, args.p4_decks, args.p4_cards)),
        "p5": ("p5_ood",
               lambda: ood.probe5(ctx, sample, args.p5_trunc_decks, args.p5_land_samples)),
    }
    return {key: job() for name, (key, job) in jobs.items() if name in want}


def run(args: argparse.Namespace) -> None:
    if args.out is None:
        args.out = args.out_dir / OUT_NAME

    pl.apply_presets(args, SIZES)
    want = selected_probes(args.probes)

    torch.manual_seed(SEED)
    t_start = time.time()
    banner("# T6 -- mechanism probes of the gen-4 sealed scorer")
    print(f"loading scorer (device={args.device or 'auto'}) ...")
    ctx = Ctx(args)
    print_model(ctx, args)

    sample = load_sample(ctx, args.decks)
    m_meta = load_validation_matches(ctx, args.match_file, args.matches) if "p1" in want else {}

    res = {"meta": build_meta(args, ctx, sample, want), "full_scores": score_summary(sample.scores)}
    res["meta"]["match_corpus"] = m_meta
    res.update(run_probes(ctx, sample, args, want))

    res["meta"]["seconds"] = round(time.time() - t_start, 1)
    write_json(args.out, res)
    print(f"\n\nwrote {args.out}  ({res['meta']['seconds']}s total)")


if __name__ == "__main__":
    sys.exit(main())
