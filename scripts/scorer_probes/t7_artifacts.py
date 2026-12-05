"""T7: training-data artifacts of the gen-4 sealed scorer.

Four probes, each asking whether a distinct property of the *training corpus*
(not of Magic) is baked into the scorer's opinions.

A -- Builder fingerprint (H-fingerprint), CPU.
    The corpus mixes Forge-built decks with model-built decks, and the two
    families have different macro signatures (most visibly: the gen builders
    always emit exactly 23 nonland cards, Forge's builders emit ~22 and vary). A
    logistic regression on six macro features recovers which family built a
    deck; if the scorer's score still tracks that recovered family probability
    after controlling for the deck's mean card quality, the scorer is partly
    scoring the *builder's signature* rather than the cards.

B -- Land-count opinion (H-landcount), GPU.
    The scorer only ever sees nonbasic cards, so a deck's basic-land count is
    invisible to it and "how many nonland cards does it want?" IS its land-count
    opinion. For real gen-4 pool/deck pairs we build a 22-nonland-card deck, the actual
    23-nonland-card, and a 24-nonland-card version of each deck and ask which it prefers,
    overall and as a function of the deck's curve.

C -- Per-set blind spots + score->win-prob calibration (H-perset), GPU.
    Validation gen5-vs-gen4/forge matches: pairwise accuracy sliced by set, and
    a decile calibration table mapping score margin to empirical win rate.

D -- Sibling-checkpoint agreement (H-swap-resolution), GPU, plus two
    card-level joins against Forge's own annotations (forge_hints.csv):
    "borrowed human taste" (draft rankings vs winnability labels) and "blacklist
    inheritance" (AI:RemoveDeck cards vs matched controls).
    Three checkpoints trained on the same data with different bodies/weighting
    are asked to rank the same 20 single-card swaps per deck. High agreement on
    whole decks but low agreement on swaps means deck search's
    single-swap decisions are model noise, not signal.

Read-only w.r.t. the repo and the Y: drive. `--smoke` runs everything tiny on
CPU. Results land in t7_results.json.
"""


from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib import corpora
from _lib.jsonio import write_json
from _lib.probe_run import add_out_dir_argument, run_probe
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import DeckBank, Preset
from scorer_probes.t7_artifacts_parts.calibration import probe_c
from scorer_probes.t7_artifacts_parts.common import (
    SEED,
    AlignedPair,
    LabelOf,
    PairSampler,
    Scoring,
)
from scorer_probes.t7_artifacts_parts.fingerprint import load_t0, probe_a
from scorer_probes.t7_artifacts_parts.forge_joins import probe_d_joins
from scorer_probes.t7_artifacts_parts.land_count import probe_b
from scorer_probes.t7_artifacts_parts.siblings import probe_d_swaps

OUT_NAME = "t7_results.json"
PROD = "prod_mwlog_ff2176"
# The production scorer, then its two unweighted siblings: the flag naming each.
SIBLING_FLAGS = {
    PROD: "scorer_checkpoint",
    "unw_small_ff1088": "unweighted_small_checkpoint",
    "unw_big_ff2176": "unweighted_big_checkpoint",
}
SCORED = {"B", "C", "D"}      # the sections that load the scorer
PAIRED = {"B", "D"}           # the sections that read the aligned pairs and labels
MIN_N_PER_SET = Preset(30, 3)  # probe C: matches a set needs to be ranked

SIZES = {
    "b_decks": Preset(800, 12),
    "d_decks": Preset(300, 8),
    "d_swaps": Preset(20, 4),
    "c_limit": Preset(None, 300),
    "a_rows": Preset(None, 4000),
    "chunk": Preset(256, 32),
}


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    pl.add_scorer_arguments(ap)
    pl.add_context_corpus_arguments(ap)
    pl.add_match_file_argument(ap)
    ap.add_argument("--unweighted-small-checkpoint", type=Path, required=True,
                    help="Section D: the unweighted ff1088 sibling scorer.")
    ap.add_argument("--unweighted-big-checkpoint", type=Path, required=True,
                    help="Section D: the unweighted ff2176 sibling scorer.")
    ap.add_argument("--t0-decks", type=Path, required=True,
                    help="Section A: t0_decks.csv, written by t0_landscape.py.")
    ap.add_argument("--forge-hints", type=Path, required=True,
                    help="Section D: forge_hints.csv, written by forge_hints.py.")
    add_out_dir_argument(ap)
    ap.add_argument("--smoke", action="store_true",
                    help="CPU, tiny samples in every section")
    ap.add_argument("--only", default="ABCD",
                    help="subset of sections to run, e.g. 'AC'")
    ap.add_argument("--out", type=Path, default=None,
                    help=f"JSON output path (default: {OUT_NAME} in --out-dir)")
    ap.add_argument("--b-decks", type=int, default=None)
    ap.add_argument("--c-limit", type=int, default=None,
                    help="max match lines for probe C (default: all)")
    ap.add_argument("--d-decks", type=int, default=None)
    ap.add_argument("--d-swaps", type=int, default=None)
    ap.add_argument("--a-rows", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=None)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def _device(args: argparse.Namespace) -> str | None:
    return "cpu" if args.smoke else None


@dataclass(frozen=True)
class Setup:
    """What sections B, C and D read: the arguments, the scorer kit, the
    winnability labels and the aligned pairs."""

    args: argparse.Namespace
    scoring: Scoring | None
    winnability_labels: dict
    pairs: list[AlignedPair]


def _meta(args: argparse.Namespace, sections: set[str]) -> dict:
    corpus = pl.ContextCorpus.from_args(args)
    return {
        "seed": SEED, "smoke": args.smoke, "sections": sorted(sections),
        "b_decks": args.b_decks, "c_limit": args.c_limit,
        "d_decks": args.d_decks, "d_swaps": args.d_swaps,
        "t0_csv": str(args.t0_decks), "hints_csv": str(args.forge_hints),
        "pools": str(corpus.pools), "decks": str(corpus.decks),
        "checkpoints": {name: str(getattr(args, flag)) for name, flag in SIBLING_FLAGS.items()},
    }


def _load_scoring(args: argparse.Namespace, meta: dict) -> Scoring:
    device = _device(args)
    print(f"\nloading production scorer (device={device or 'auto'}) ...")
    probe = pl.Probe.from_args(args, device=device)
    meta["device"] = probe.device
    print(f"device={probe.device}  d_model={probe.d_model}")
    return Scoring(probe, DeckBank(probe.embedding), args.chunk)


def _label_of(winnability_labels: dict) -> LabelOf:
    """The label lookup; the median label stands in for unlabelled cards."""
    if not winnability_labels:
        return LabelOf(winnability_labels, float("nan"))
    med = pl.median_label(winnability_labels)
    print(f"winnability labels: {len(winnability_labels)} cards, "
          f"median shrunk_play_score {med:+.4f} (fallback for unlabeled)")
    return LabelOf(winnability_labels, med)


def _aligned_pairs(args: argparse.Namespace, sections: set[str], sampler: PairSampler,
                   meta: dict) -> list[AlignedPair]:
    want = max(args.b_decks if "B" in sections else 0,
               args.d_decks if "D" in sections else 0)
    pairs, pstats = sampler.sample(pl.ContextCorpus.from_args(args), want)
    print(f"aligned gen4-256 pairs: kept {len(pairs)} of {want} requested; "
          "skips " + str(dict((k, v) for k, v in pstats.items()
                              if 'line' not in k and k != 'pairs_used')))
    meta["pair_stats"] = dict(pstats)
    return pairs


def _setup(args: argparse.Namespace, sections: set[str], meta: dict) -> Setup:
    scoring = _load_scoring(args, meta) if SCORED & sections else None
    if not PAIRED & sections:
        return Setup(args, scoring, {}, [])
    winnability_labels = corpora.load_winnability_labels(args.winnability_labels)
    sampler = PairSampler(scoring.bank, _label_of(winnability_labels))
    return Setup(args, scoring, winnability_labels, _aligned_pairs(args, sections, sampler, meta))


def _section_b(s: Setup) -> dict:
    return {"B_land_count": probe_b(s.scoring, s.pairs[:s.args.b_decks])}


def _section_c(s: Setup) -> dict:
    args = s.args
    min_n = MIN_N_PER_SET.smoke if args.smoke else MIN_N_PER_SET.full
    return {"C_per_set_calibration": probe_c(s.scoring, args.match_file, args.c_limit,
                                             min_n=min_n)}


def _section_d(s: Setup) -> dict:
    args = s.args
    probes = {PROD: s.scoring.probe}
    for name, flag in SIBLING_FLAGS.items():
        if name != PROD:
            print(f"\nloading sibling scorer {name} ...")
            probes[name] = pl.Probe(getattr(args, flag), args.cards_path, device=_device(args))
    return {"D_sibling_agreement": probe_d_swaps(probes, s.scoring, s.pairs[:args.d_decks],
                                                 args.d_swaps),
            "D_forge_annotation_joins": probe_d_joins(s.winnability_labels, args.forge_hints)}


# The sections that run after the scorer, labels and pairs are loaded.
SCORED_SECTIONS = (("B", _section_b), ("C", _section_c), ("D", _section_d))


def run(args: argparse.Namespace) -> None:
    pl.apply_presets(args, SIZES)
    if args.out is None:
        args.out = args.out_dir / OUT_NAME
    sections = set(args.only.upper())
    print(f"t7_artifacts: sections={''.join(sorted(sections))} "
          f"smoke={args.smoke} seed={SEED}")
    results: dict = {"meta": _meta(args, sections)}
    if "A" in sections:
        results["A_builder_fingerprint"] = probe_a(load_t0(args.t0_decks, args.a_rows))
    setup = _setup(args, sections, results["meta"])
    for letter, section in SCORED_SECTIONS:
        if letter in sections:
            results.update(section(setup))
    write_json(args.out, results)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
