"""T5: input-block ablation of the gen-4 sealed scorer on validation matches.

Per-card input is (text || det): the leading ``d_model - 32`` dims are the
sealed-trained encoder's pooled card vector, the trailing 32 are deterministic
script features (pips, MV, color flags, P/T, is_land, ...).

Question (experiments/2026-05-02-deterministic-feature-reliance.md): how much
of the scorer's validation ranking ability comes from each block?

Five inference-time conditions, each a transformation applied to the RAW 544-dim
vector of EVERY card of EVERY deck (the model normalizes the trailing det block
itself, so all edits happen pre-normalization, in raw space):

    full          unmodified
    text_mean     text block <- corpus-mean pooled card vector (per-card text info gone)
    text_shuffle  text block permuted within each deck (identity gone, bag kept)
    det_mean      det block  <- corpus-mean det vector
    both_mean     both        (floor: what does deck size alone predict?)

Corpus means are taken over the *distinct cards* of the eval decks, one vote per
distinct card.

Eval corpus: matches-b07/match-outcomes-gen5-vs-gen4-forge.txt, which postdates
the gen-4 scorer's training cutoff, so none of its matches is in the training set.

``--groups`` asks instead which of the 32 deterministic features the scorer
reads: each condition erases one feature group's slots to their corpus means
and keeps everything else. Two variance reductions make the small per-group
effects resolvable. Both post-cutoff corpora are scored (gen5-vs-gen4-forge
and gen4-vs-forge-best-gen3, ~21.5K matches -- the second was generated
2026-05-19..21, after the scorer's 2026-05-18 training run), and significance
comes from the paired per-match difference against the full model
(condition-correct minus full-correct), whose standard error is set by the
prediction flip rate rather than the base accuracy. Writes ``t5_groups.json``
(consumed by ``make_figures.py``).

Read-only w.r.t. the repo and the Y: drive.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.jsonio import write_json
from _lib.markdown import banner, print_table
from _lib.markdown import num as fmt
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import Summary, coin_flip_band, pairwise_correct, pearson, spearman
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import DeckBank, Preset

from sealed.domain import card_embedding_layout as layout

DEFAULT_OUT = "t5_ablation.json"
GROUPS_OUT = "t5_groups.json"
SEED = 42
BATCH = 1024

CONDITIONS = ["full", "text_mean", "text_shuffle", "det_mean", "both_mean"]
PAIR_TABLE_CONDITIONS = ["full", "text_mean", "det_mean"]

# --groups conditions: label -> indices within the trailing deterministic block
GROUPS = {
    "is_land": [layout.IS_LAND],
    "mana cost (pips+generic+X+MV)": list(range(layout.COLOR_PIPS.start, layout.MANA_VALUE + 1)),
    "color pips only": list(range(layout.COLOR_PIPS.start, layout.COLORLESS_PIP + 1)),
    "mana value only": [layout.MANA_VALUE],
    "color flags": list(range(layout.COLOR_FLAGS.start, layout.IS_COLORLESS + 1)),
    "mana production": list(range(layout.PRODUCES_COLORS.start, layout.MANA_PRODUCED + 1)),
    "power/toughness/loyalty": [layout.POWER, layout.TOUGHNESS, layout.LOYALTY],
    f"all {layout.FEATURE_COUNT}": list(range(layout.FEATURE_COUNT)),
}


SIZES = {
    "device": Preset(None, "cpu"),
    "limit": Preset(None, 200),
}


@dataclass(frozen=True)
class CorpusMeans:
    """The raw-space mean card embedding over the distinct cards of the scored
    decks, one vote per card, split into its text and deterministic blocks."""

    text: np.ndarray
    det: np.ndarray
    n_cards: int

    @classmethod
    def of(cls, bank: DeckBank, decks: list[int], pooled_vector_dim: int) -> CorpusMeans:
        names = {c for i in decks for c in bank.keys[i]}
        mean = np.stack([bank.emb[n] for n in sorted(names)]).mean(axis=0)
        return cls(mean[:pooled_vector_dim].copy(), mean[pooled_vector_dim:].copy(), len(names))


@dataclass(frozen=True)
class Condition:
    """One inference-time edit of every card of every deck: a ``CONDITIONS``
    name, or a ``GROUPS`` label erasing that group's slots to the corpus means."""

    name: str
    means: CorpusMeans

    def apply(self, mat: np.ndarray, idx: int) -> np.ndarray:
        """Edit deck ``idx``'s fresh raw card matrix in place."""
        if self.name == "full":
            return mat
        if self.name in GROUPS:
            return self._erase_group(mat)
        return self._erase_blocks(mat, idx)

    def _erase_group(self, mat: np.ndarray) -> np.ndarray:
        idx = GROUPS[self.name]
        pooled_vector_dim = len(self.means.text)
        mat[:, [pooled_vector_dim + i for i in idx]] = self.means.det[idx]
        return mat

    def _erase_blocks(self, mat: np.ndarray, idx: int) -> np.ndarray:
        pooled_vector_dim = len(self.means.text)
        if self.name in ("text_mean", "both_mean"):
            mat[:, :pooled_vector_dim] = self.means.text
        if self.name in ("det_mean", "both_mean"):
            mat[:, pooled_vector_dim:] = self.means.det
        if self.name == "text_shuffle":
            perm = np.random.default_rng([SEED, idx]).permutation(mat.shape[0])
            mat[:, :pooled_vector_dim] = mat[perm, :pooled_vector_dim]
        return mat


@dataclass
class ValidationMatches:
    """The decided matches of the match files whose decks are all embeddable,
    the bank holding their decks, and the parse/drop tallies."""

    files: list[Path]
    bank: DeckBank
    matches: list[pl.BankedMatch] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)

    def load(self, limit: int | None) -> None:
        for path in self.files:
            rows, undecided, malformed = pl.decided_matches(path, limit)
            self.counts.update(parsed=len(rows), undecided=undecided, malformed=malformed)
            print(f"{path.name}: {len(rows)} decided matches "
                  f"({undecided} undecided, {malformed} malformed)")
            kept, dropped = pl.bank_matches(self.bank, rows)
            self.counts["dropped"] += dropped
            self.matches += kept

    @property
    def pair_counts(self) -> Counter:
        return Counter(m.pair for m in self.matches)


def paired_stats(correct: np.ndarray, full_correct: np.ndarray) -> dict:
    """The accuracy change against the full model, paired per match: its SE
    is set by the flip rate alone (0 with a single match)."""
    paired = correct - full_correct
    s = Summary.of(paired)
    se = s.se if s.n > 1 else 0.0
    return {"d_acc": float(paired.mean()), "paired_se": se,
            "z": float(paired.mean() / se) if se > 0 else 0.0,
            "flip_rate": float((paired != 0).mean())}


def condition_metrics(scores: np.ndarray, full: np.ndarray, index: pl.MatchIndex,
                      pairs: list[str]) -> dict:
    diff, full_diff = index.margin(scores), index.margin(full)
    correct = pairwise_correct(diff)
    return {
        "n_matches": int(len(diff)),
        "acc": float(correct.mean()),
        "acc_strict": float((diff > 0).mean()),
        "tie_rate": float((diff == 0).mean()),
        # same sign as the full model's ranking
        "rank_agree_with_full": float(pairwise_correct(diff * full_diff).mean()),
        "mean_abs_score_shift": float(np.abs(scores - full).mean()),
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std()),
        **paired_stats(correct, pairwise_correct(full_diff)),
        "per_pair": pl.per_pair_accuracy(correct, pairs),
        "pearson_vs_full": pearson(scores, full),
        "spearman_vs_full": spearman(scores, full),
    }


def print_meta(meta: dict) -> None:
    print(f"eval files       : {', '.join(meta['match_files'])}")
    print(f"matches parsed   : {meta['matches_parsed']} "
          f"(undecided dropped {meta['matches_undecided']}, "
          f"no-embedding dropped {meta['matches_dropped_missing']})")
    print(f"matches scored   : {meta['matches_scored']}")
    print(f"distinct decks   : {meta['distinct_decks']} "
          f"of {meta['deck_instances']} instances")
    print(f"distinct cards   : {meta['distinct_cards']} "
          f"(missing embeddings: {meta['missing_cards']})")
    print(f"d_model={meta['d_model']}  pooled_vector_dim={meta['pooled_vector_dim']}  "
          f"det_dim={meta['det_dim']}  device={meta['device']}")


def print_groups_report(res: dict) -> None:
    banner("T5 DETERMINISTIC-GROUP ERASURES")
    print_meta(res["meta"])
    cond = res["conditions"]
    print(f"\nfull model acc = {cond['full']['acc']:.4f}  "
          f"(n={cond['full']['n_matches']})\n")
    print_table(["group erased", "features", "d-acc", "paired SE", "z", "flip%",
                 "spearman vs full"],
                [[g, len(GROUPS[g]), f"{m['d_acc']:+.4f}", f"{m['paired_se']:.4f}",
                  f"{m['z']:+.1f}", f"{100 * m['flip_rate']:.2f}", fmt(m["spearman_vs_full"], 3)]
                 for g, m in ((g, cond[g]) for g in GROUPS)])


def print_report(res: dict) -> None:
    cond = res["conditions"]

    banner("T5 ABLATION SUMMARY")
    print_meta(res["meta"])

    print("\n### Condition summary\n")
    print_table(["condition", "acc", "acc(strict)", "tie%", "pearson vs full",
                 "spearman vs full", "rank-agree w/ full", "mean abs shift"],
                [[c, fmt(m["acc"]), fmt(m["acc_strict"]), f"{100 * m['tie_rate']:.1f}%",
                  fmt(m["pearson_vs_full"]), fmt(m["spearman_vs_full"]),
                  fmt(m["rank_agree_with_full"]), fmt(m["mean_abs_score_shift"], 3)]
                 for c, m in ((c, cond[c]) for c in CONDITIONS)])

    print("\n### Accuracy by method pair\n")
    full_pairs = cond["full"]["per_pair"]
    print_table(["pair", "n"] + PAIR_TABLE_CONDITIONS,
                [[p, full_pairs[p]["n"]]
                 + [fmt(cond[c]["per_pair"][p]["acc"], 3) for c in PAIR_TABLE_CONDITIONS]
                 for p in sorted(full_pairs, key=lambda p: -full_pairs[p]["n"])])
    print_interpretation(cond)


def print_interpretation(cond: dict) -> None:
    a = {c: cond[c]["acc"] for c in CONDITIONS}
    print("\n### Interpretation\n")
    print(f"acc(full)                          = {fmt(a['full'])}")
    print(f"acc(full) - acc(text_mean)         = {fmt(a['full'] - a['text_mean'])}"
          "   <- contribution of per-card TEXT identity")
    print(f"acc(full) - acc(det_mean)          = {fmt(a['full'] - a['det_mean'])}"
          "   <- contribution of DETERMINISTIC features")
    print(f"acc(full) - acc(text_shuffle)      = {fmt(a['full'] - a['text_shuffle'])}"
          "   <- value of WHICH card carries WHICH text")
    print(f"acc(text_shuffle) - acc(text_mean) = "
          f"{fmt(a['text_shuffle'] - a['text_mean'])}"
          "   <- value of the deck-level BAG of pooled card vectors")
    print(f"acc(both_mean)                     = {fmt(a['both_mean'])}"
          "   <- deck-size-only floor")

    n = cond["full"]["n_matches"]
    band = coin_flip_band(n)
    print(f"\n(noise band: +/-{band:.4f} = 2 SE at n={n})")
    print_pairing_reading(a, band)
    print_floor_reading(a["both_mean"], band)
    print(f"  (tie rate under both_mean = "
          f"{100 * cond['both_mean']['tie_rate']:.1f}%, scored 0.5 each; "
          "equal-size decks are exactly tied by construction, so `acc` is the "
          "meaningful column here and `acc_strict` is not.)")

    print("\n- Score fidelity: mean |dScore| vs full is "
          + ", ".join(f"{c}={fmt(cond[c]['mean_abs_score_shift'], 3)}"
                      for c in CONDITIONS[1:])
          + f"; full score std = {fmt(cond['full']['score_std'], 3)}.")


def print_pairing_reading(a: dict, band: float) -> None:
    if abs(a["text_shuffle"] - a["full"]) <= band:
        print("\n- text_shuffle ~= full (within noise): the scorer reads the "
              "deck's BAG of pooled card vectors, not which card each vector is "
              "attached to -- the per-card text/det pairing carries little "
              "ranking signal.")
    else:
        print("\n- text_shuffle < full (beyond noise): the scorer does use the "
              "per-card pairing of text with deterministic features, not just "
              "the deck-level bag of pooled card vectors.")


def print_floor_reading(bm: float, band: float) -> None:
    if abs(bm - 0.5) <= band:
        print(f"- both_mean = {fmt(bm)} ~ 0.5 (within noise): with all card "
              "content erased, deck size alone carries no validation signal, so "
              "0.5 is the true floor and the gains above are real.")
    elif bm > 0.5:
        print(f"- both_mean = {fmt(bm)} is ABOVE 0.5 (beyond noise): nonbasic "
              "deck SIZE alone predicts the winner -- size leaks builder "
              "identity (builders differ systematically in card count, and the "
              "size the scorer prefers is the one that wins). Treat this as the "
              "real floor, not 0.5.")
    else:
        print(f"- both_mean = {fmt(bm)} is BELOW 0.5 (beyond noise): deck size "
              "alone ANTI-predicts the winner -- the scorer's size preference "
              "points the wrong way on validation data. Also a size leak, with "
              "inverted sign; the honest floor is |acc-0.5| either way.")


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    pl.add_scorer_arguments(ap, winnability_labels=False)
    pl.add_match_file_argument(ap)
    ap.add_argument("--groups-match-file", type=Path, default=None,
                    help="With --groups: the other post-cutoff Bo7 match file "
                         "(gen-4 against Forge's best and gen-3); required then.")
    add_out_dir_argument(ap)
    ap.add_argument("--limit", type=int, default=None,
                    help="max matches to parse (default: all)")
    ap.add_argument("--out", type=Path, default=None,
                    help=f"JSON output path (default {DEFAULT_OUT}, "
                         f"{GROUPS_OUT} with --groups, in --out-dir)")
    ap.add_argument("--groups", action="store_true",
                    help="erase deterministic-feature groups over both post-cutoff corpora")
    ap.add_argument("--smoke", action="store_true",
                    help="CPU, 200 matches (unless --limit given)")
    ap.add_argument("--batch", type=int, default=BATCH)
    args = ap.parse_args()
    if args.groups and args.groups_match_file is None:
        ap.error("--groups needs --groups-match-file")
    return run_probe(args, lambda: run(args), __file__)


def load_probe(args: argparse.Namespace) -> tuple[pl.Probe, int]:
    """The scorer and its text width, reported."""
    print(f"loading scorer (device={args.device or 'auto'}) ...")
    probe = pl.Probe.from_args(args, device=args.device)
    pooled_vector_dim = probe.d_model - pl.layout.FEATURE_COUNT
    print(f"d_model={probe.d_model}  text[0:{pooled_vector_dim}]  "
          f"det[{pooled_vector_dim}:{probe.d_model}]  device={probe.device}")
    return probe, pooled_vector_dim


def load_validation_matches(args: argparse.Namespace, probe: pl.Probe) -> ValidationMatches:
    """The validation matches, reported; exits when none is usable."""
    files = [args.match_file, args.groups_match_file] if args.groups else [args.match_file]
    # Decks are canonicalized to sorted order, which both dedups more and makes
    # the text_shuffle permutation reproducible.
    validation = ValidationMatches(files, DeckBank(probe.embedding))
    validation.load(args.limit)
    bank = validation.bank
    print(f"kept {len(validation.matches)} matches "
          f"({validation.counts['dropped']} dropped for missing "
          f"embeddings); {len(bank.keys)} distinct decks; "
          f"{len(bank.emb)} distinct cards; {len(bank.missing)} cards unembeddable")
    if not validation.matches:
        raise SystemExit("no usable matches")

    print("\nmatches per method pair:")
    for p, n in validation.pair_counts.most_common():
        print(f"  {p:<28} {n}")
    return validation


def build_meta(args: argparse.Namespace, probe: pl.Probe, validation: ValidationMatches,
               means: CorpusMeans) -> dict:
    counts, bank = validation.counts, validation.bank
    return {
        "match_files": [str(p) for p in validation.files],
        "matches_parsed": counts["parsed"],
        "matches_undecided": counts["undecided"],
        "matches_malformed": counts["malformed"],
        "matches_dropped_missing": counts["dropped"],
        "matches_scored": len(validation.matches),
        "deck_instances": 2 * len(validation.matches),
        "distinct_decks": len({i for m in validation.matches for i in (m.win, m.lose)}),
        "distinct_cards": len(bank.emb),
        "missing_cards": sorted(bank.missing)[:50],
        "n_missing_cards": len(bank.missing),
        "mean_over_cards": means.n_cards,
        "d_model": probe.d_model,
        "pooled_vector_dim": len(means.text),
        "det_dim": pl.layout.FEATURE_COUNT,
        "device": probe.device,
        "seed": SEED,
        "limit": args.limit,
        "checkpoint": str(args.scorer_checkpoint),
        "pair_counts": dict(validation.pair_counts),
        "group_features": {g: len(GROUPS[g]) for g in GROUPS} if args.groups else {},
    }


def run(args: argparse.Namespace) -> None:
    pl.apply_presets(args, SIZES)
    conditions = ["full", *GROUPS] if args.groups else CONDITIONS
    out = args.out or args.out_dir / (GROUPS_OUT if args.groups else DEFAULT_OUT)

    probe, pooled_vector_dim = load_probe(args)
    validation = load_validation_matches(args, probe)
    index = pl.MatchIndex.of(validation.matches)
    means = CorpusMeans.of(validation.bank, index.decks, pooled_vector_dim)
    print(f"\ncorpus mean over {means.n_cards} distinct cards "
          f"(|text|={np.linalg.norm(means.text):.3f}, "
          f"|det|={np.linalg.norm(means.det):.3f})")

    scores: dict[str, np.ndarray] = {}
    for cond in conditions:
        print(f"scoring {len(index.decks)} decks under condition {cond!r} ...")
        scores[cond] = validation.bank.score_all(probe, index.decks, args.batch,
                                           transform=Condition(cond, means).apply)

    pairs = [m.pair for m in validation.matches]
    res = {
        "meta": build_meta(args, probe, validation, means),
        "conditions": {c: condition_metrics(scores[c], scores["full"], index, pairs)
                       for c in conditions},
    }
    write_json(out, res)
    print(f"\nwrote {out}")

    (print_groups_report if args.groups else print_report)(res)


if __name__ == "__main__":
    sys.exit(main())
