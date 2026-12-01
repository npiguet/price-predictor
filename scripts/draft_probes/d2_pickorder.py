"""D2 — the pick order: what each generation ranks first, and where that came from.

At (pack 1, pick 1) the POOL, PASSED and TAKEN blocks are empty *by
construction*, so the policy at that state is a pure card ranking with nothing
approximated away: 15 cards in, 15 logits out, no context. That makes P1P1 the
one place where "the agent's pick order" is a measurable object rather than an
inferred one. Four parts, in order of what they let the next part say:

1. **The order itself.** Every opening booster in the corpus (one per seat —
   the state depends only on the booster, not on who is sitting there), run
   through all four checkpoints. Only within-state contrasts are behavioural
   (the policy head is invariant to a per-state constant), so each state's
   logits are centred before a card's values are averaged across the boosters
   it appears in. That per-card mean is the **P1P1 scalar**.

2. **Is the colour lean unconditional?** (H6) The prior study found gen-4
   leaning W/G/B and away from U/R by ~4 pp at *off-lane* picks, which is
   consistent with either a standing colour prior or a read of what is open.
   P1P1 discriminates: nothing is open yet. Reported as both a mean centred
   logit per colour and a taken-minus-available argmax lean, gen1 alongside —
   gen-1 is distilled Forge, so a lean already in gen-1 is Forge's, not the RL's.

3. **Where does the order come from?** (H7) The P1P1 scalar is regressed on
   three sources that are mutually independent and all exogenous to the RL:
   Forge's bundled human draft rankings (itself a pick order, the best
   yardstick available), the scorer's own marginal card value ``v_swap``, and
   the encoder's leading text axes (PC1 = played-rate, PC2 = winnability) plus
   the 32 deterministic dims. ``shrunk_score_play`` rides along as a column but
   is the encoder's *training label* and therefore not an independent grader.
   Headline: does gen-4 sit closer to or further from the human order than
   gen-1? Then the gen4-minus-gen1 shift is cut by card category, because the
   reward demotes removal below generic bodies while gen-1 inherits Forge's
   partly-human order — the prediction under test is a negative removal shift.

4. **How much of the policy IS that fixed order?** (H2) Over every pick of the
   gen-4-labelled seats, how often each model's real argmax equals the argmax
   of its own P1P1 scalar restricted to the cards in that pack. The complement
   is everything context does.

Inference only: frozen checkpoints, recorded states, no training, nothing under
``src/`` or ``models/`` touched.

Usage
-----
    python scripts/draft_probes/d2_pickorder.py
    python scripts/draft_probes/d2_pickorder.py --limit-drafts 100 --part4-drafts 50
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _domain.card import Card
from _domain.card_features import card_features
from _lib.corpora import card_column
from _lib.csvio import write_csv
from _lib.jsonio import write_json
from _lib.markdown import banner, print_table
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import ols, spearman
from draft_corpus_common import WUBRG, ColourResolver
from draft_probes import probe_lib as dpl
from draft_probes.probe_lib import (
    COMPARED,
    CardTable,
    PickSample,
    argmaxes,
    centred,
    colour_split,
    iter_corpus_states,
    iter_runners,
    replay_fidelity,
)

from sealed.domain.card_embedding_layout import FEATURE_COUNT
from sealed.infrastructure.converted_card_locator import ConvertedCardLocator

GENS = list(COMPARED)
COLOURS = list(WUBRG) + ["C"]
# What this script writes into --out-dir.
OUTPUT = "d2_pickorder.json"
VALUES = "d2_p1p1_values.csv"
LOGITS = "d2_p1p1_logits.csv"
# The card-value sources each model's P1P1 scalar is set against, by name.
HUMAN_SOURCE = "human_draft_rank"
SCORER_SOURCE = "scorer_v_swap"
PC1_SOURCE = "text_pc1"
PC2_SOURCE = "text_pc2"
SCORE_PLAY_SOURCE = "shrunk_score_play (NOT independent)"
SOURCES = (HUMAN_SOURCE, SCORER_SOURCE, PC1_SOURCE, PC2_SOURCE, SCORE_PLAY_SOURCE)
# The model every other one is compared with in the headline and the category shift.
REFERENCE = "gen1"
# Seeds the paired bootstrap of the headline.
BOOTSTRAP_SEED = 7
# A deterministic embedding dimension enters the R² decomposition only when it
# varies across the cards by more than this standard deviation.
MIN_DET_STD = 1e-9


# --------------------------------------------------------------------------
# Part 1 — the P1P1 states and the per-card scalar
# --------------------------------------------------------------------------

def p1p1_samples(corpus: Path, table: CardTable, limit_drafts: int | None) -> list[PickSample]:
    """One sample per distinct opening booster, from every seat of every draft.

    Boosters are deduped on their (sorted) card multiset: the P1P1 state holds
    nothing but the pack, so two seats opening the same 15 cards are the same
    state and would double-count in the per-card average.
    """
    seen: set[tuple[str, ...]] = set()
    out: list[PickSample] = []
    for sample in iter_corpus_states(corpus, table, dpl.StateFilter(
            limit_drafts=limit_drafts, clocks=[(1, 1)])):
        key = tuple(sorted(sample.pack_names))
        if key not in seen:
            seen.add(key)
            out.append(sample)
    return out


def card_scalars(samples, cent) -> tuple[dict[str, float], Counter]:
    """Per-card mean centred P1P1 logit, plus how many boosters it appeared in."""
    total: defaultdict[str, float] = defaultdict(float)
    n: Counter = Counter()
    for s, c in zip(samples, cent):
        for name, v in zip(s.pack_names, c):
            total[name] += float(v)
            n[name] += 1
    return {k: total[k] / n[k] for k in total}, n


@dataclass(frozen=True)
class StateSets:
    """The two state sets every model runs on: the distinct opening boosters,
    and every pick of the ``seat_label`` seats (part 4)."""

    p1: list[PickSample]
    allpicks: list[PickSample]
    seat_label: str


@dataclass
class Runs:
    """Every model's outputs over both state sets."""

    p1_cent: dict[str, list[np.ndarray]]
    scalar: dict[str, dict[str, float]]
    appear: Counter
    ap_arg: dict[str, np.ndarray]
    replay: dict[str, float]
    checkpoints: dict[str, str]


def run_models(table: CardTable, models: dict[str, Path], states: StateSets,
               batch: int) -> Runs:
    """Every model over both state sets: centred P1P1 logits, per-card scalars,
    and the all-picks argmax."""
    runs = Runs({}, {}, Counter(), {}, {}, {})
    for gen, runner in iter_runners(table, batch, models):
        runs.checkpoints[gen] = str(models[gen])
        runs.p1_cent[gen] = centred(runner.logits(states.p1))
        runs.scalar[gen], runs.appear = card_scalars(states.p1, runs.p1_cent[gen])
        lg = runner.logits(states.allpicks)
        runs.ap_arg[gen] = argmaxes(lg)
        runs.replay[gen] = replay_fidelity(states.allpicks, lg)
        print(f"  {gen}: P1P1 done, all-picks done "
              f"(self-replay on {states.seat_label} seats {runs.replay[gen]:.4f})")
    return runs


@dataclass(frozen=True)
class Scalars:
    """The models that ran, the cards with a scalar, and each model's scalars."""

    gens: list[str]
    cards: list[str]
    scalar: dict[str, dict[str, float]]
    appear: Counter

    @classmethod
    def of(cls, runs: Runs, min_appearances: int) -> Scalars:
        cards = sorted(c for c in runs.appear if runs.appear[c] >= min_appearances)
        return cls([g for g in GENS if g in runs.scalar], cards, runs.scalar, runs.appear)

    def y(self) -> dict[str, np.ndarray]:
        """Each model's scalars over ``cards``, in that order."""
        return {g: np.array([self.scalar[g][c] for c in self.cards]) for g in self.gens}


def write_logits_csv(out_dir: Path, p1, p1_cent, gens) -> None:
    columns = (["booster", "set_code", "card", "taken_in_corpus"]
               + [f"centred_logit_{g}" for g in gens])
    write_csv(out_dir / LOGITS,
              (dict(zip(columns, [i, s.set_code, name, int(j == s.target)]
                        + [f"{p1_cent[g][i][j]:.6f}" for g in gens]))
               for i, s in enumerate(p1) for j, name in enumerate(s.pack_names)),
              columns)


# --------------------------------------------------------------------------
# Part 3 inputs — the exogenous card-value sources
# --------------------------------------------------------------------------

def read_forge_hints(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rank = r.get("draft_rank") or ""
            rows[r["name"]] = {
                # .rnk files are normalized rank in (0,1], lower = better, so
                # the sign is flipped to make "higher = better" everywhere.
                "human_value": -float(rank) if rank else None,
                "ai_remove_deck": int(r.get("ai_remove_deck") or 0),
            }
    return rows


def card_category(feats: dict) -> str:
    if feats.get("is_creature"):
        return "creature"
    if feats.get("is_removal"):
        return "noncreature removal"
    if feats.get("draws_cards"):
        return "card draw"
    return "other"


def card_meta(args, cards, table: CardTable, colour_of: ColourResolver) -> dict[str, dict]:
    """Per card: colours, category, the exogenous card values, and its leading
    text axes plus deterministic features read off its embedding."""
    locator = ConvertedCardLocator(args.cards_path)
    hints = read_forge_hints(args.forge_hints)
    v_swap = card_column(args.card_values, "v_swap")
    score_play = card_column(args.card_values, "shrunk_score_play")
    pca = np.load(args.text_pca)
    pc_mean, pc_comp = pca["mean"], pca["components"]

    mat = table.matrix()
    meta: dict[str, dict] = {}
    for name in cards:
        row = table.index(name)
        pcs, det = (None, None), None
        if row is not None:
            proj = (mat[row][:-FEATURE_COUNT] - pc_mean) @ pc_comp[:2].T
            pcs = (float(proj[0]), float(proj[1]))
            det = mat[row][-FEATURE_COUNT:].astype(np.float64)
        text = locator.load_text(name)
        h = hints.get(name, {})
        meta[name] = {
            "colours": sorted(colour_of(name)),
            "category": card_category(card_features(Card(text)) if text else {}),
            "human_value": h.get("human_value"),
            "ai_remove_deck": h.get("ai_remove_deck"),
            "v_swap": v_swap.get(name),
            "shrunk_score_play": score_play.get(name),
            "pc1": pcs[0], "pc2": pcs[1], "det": det,
        }
    return meta


def _cell(v, fmt):
    return "" if v is None else format(v, fmt)


def _values_row(name: str, m: dict, scalars: Scalars) -> list:
    return [
        name, scalars.appear[name], "".join(m["colours"]) or "C", m["category"],
        _cell(m["human_value"], ".6f"),
        "" if m["ai_remove_deck"] is None else m["ai_remove_deck"],
        _cell(m["v_swap"], ".6f"), _cell(m["shrunk_score_play"], ".6f"),
        _cell(m["pc1"], ".4f"), _cell(m["pc2"], ".4f"),
    ] + [f"{scalars.scalar[g][name]:.6f}" for g in scalars.gens]


def write_values_csv(out_dir: Path, scalars: Scalars, meta: dict[str, dict]) -> None:
    columns = (["card", "n_boosters", "colours", "category",
                "human_value_neg_draft_rank", "ai_remove_deck", "v_swap",
                "shrunk_score_play_NOT_INDEPENDENT", "text_pc1", "text_pc2"]
               + [f"p1p1_{g}" for g in scalars.gens])
    write_csv(out_dir / VALUES,
              (dict(zip(columns, _values_row(name, meta[name], scalars)))
               for name in scalars.cards),
              columns)


# --------------------------------------------------------------------------
# Part 2 — the unconditional colour prior
# --------------------------------------------------------------------------

def identity_weights(ids: frozenset) -> np.ndarray:
    """A card's weight on each of ``COLOURS``: its colours split evenly
    (``colour_split``), or all of it on ``C`` when it is colourless."""
    return np.append(colour_split(ids), 0.0 if ids else 1.0)


def _per_colour(weights: np.ndarray) -> dict[str, float]:
    return dict(zip(COLOURS, weights.tolist()))


def _colour_sums(p1, cent, colour_of) -> tuple[dict, dict, dict]:
    """Per colour, over one model's P1P1 states: the weighted sum of the
    centred logits, the summed weight, and the weight of the argmax picks."""
    wsum, wn, taken = (np.zeros(len(COLOURS)) for _ in range(3))
    for s, cvec in zip(p1, cent):
        for name, v in zip(s.pack_names, cvec):
            weights = identity_weights(colour_of(name))
            wsum += float(v) * weights
            wn += weights
        taken += identity_weights(colour_of(s.pack_names[int(np.argmax(cvec))]))
    return _per_colour(wsum), _per_colour(wn), _per_colour(taken)


def colour_prior(p1, p1_cent, gens, colour_of) -> dict:
    supply = np.zeros(len(COLOURS))
    for name in (name for s in p1 for name in s.pack_names):
        supply += identity_weights(colour_of(name))
    supply = _per_colour(supply)
    supply_tot = sum(supply.values())
    supply_share = {c: 100.0 * supply[c] / supply_tot for c in COLOURS}

    colour_logit, colour_lean = {}, {}
    for g in gens:
        wsum, wn, taken = _colour_sums(p1, p1_cent[g], colour_of)
        tot = sum(taken.values())
        colour_logit[g] = {c: wsum[c] / wn[c] if wn[c] else float("nan") for c in COLOURS}
        colour_lean[g] = {c: 100.0 * taken[c] / tot - supply_share[c] for c in COLOURS}
    return {"supply_share_pct": supply_share, "mean_centred_logit": colour_logit,
            "argmax_lean_pp": colour_lean}


# --------------------------------------------------------------------------
# Part 3 — attribution
# --------------------------------------------------------------------------

def r2_of(y: np.ndarray, X: np.ndarray | None) -> float:
    """OLS R² of ``y`` on ``X`` with an intercept (0.0 for the empty design)."""
    if X is None or X.shape[1] == 0:
        return 0.0
    return ols(np.column_stack([np.ones(len(y)), X]), y).r2


def _all_finite(mask: np.ndarray, columns) -> np.ndarray:
    """``mask`` narrowed to the rows where every column is finite."""
    for column in columns:
        mask &= np.isfinite(column)
    return mask


@dataclass(frozen=True)
class Grades:
    """The exogenous card-value sources over the scalar cards, NaN where a card
    has none, and every model's scalar over the same cards."""

    sources: dict[str, np.ndarray]
    det: np.ndarray
    category: np.ndarray
    y: dict[str, np.ndarray]

    @classmethod
    def of(cls, scalars: Scalars, meta: dict[str, dict]) -> Grades:
        def col(key):
            return np.array([np.nan if meta[c][key] is None else meta[c][key]
                             for c in scalars.cards])

        keys = ("human_value", "v_swap", "pc1", "pc2", "shrunk_score_play")
        det = np.array([meta[c]["det"] if meta[c]["det"] is not None
                        else np.full(FEATURE_COUNT, np.nan) for c in scalars.cards])
        return cls({name: col(key) for name, key in zip(SOURCES, keys)}, det,
                   np.array([meta[c]["category"] for c in scalars.cards]), scalars.y())

    @property
    def gens(self) -> list[str]:
        return list(self.y)


def spearman_table(grades: Grades) -> dict[str, dict]:
    """Per model: its Spearman with each source over the cards both have, then
    with every other model."""
    pair = {}
    for g, yg in grades.y.items():
        pair[g] = {}
        for sname, sv in grades.sources.items():
            ok = np.isfinite(yg) & np.isfinite(sv)
            pair[g][sname] = {"n": int(ok.sum()), "spearman": spearman(yg[ok], sv[ok])}
        pair[g].update({f"model:{h}": {"n": len(yg), "spearman": spearman(yg, yh)}
                        for h, yh in grades.y.items() if h != g})
    return pair


def _decomposition_blocks(grades: Grades) -> tuple[int, dict[str, np.ndarray], np.ndarray]:
    """The cards where every source exists (and every model's scalar), and the
    three regressor blocks over them: human, scorer, encoder."""
    src = grades.sources
    ok = (np.isfinite(src[HUMAN_SOURCE]) & np.isfinite(src[SCORER_SOURCE])
          & np.isfinite(src[PC1_SOURCE]) & np.isfinite(grades.det).all(1))
    idx = np.flatnonzero(_all_finite(ok, grades.y.values()))
    det_keep = grades.det[idx][:, grades.det[idx].std(0) > MIN_DET_STD]
    blocks = {
        "human": src[HUMAN_SOURCE][idx][:, None],
        "scorer": src[SCORER_SOURCE][idx][:, None],
        "encoder": np.column_stack([src[PC1_SOURCE][idx], src[PC2_SOURCE][idx], det_keep]),
    }
    return len(idx), blocks, idx


def _decompose(yy: np.ndarray, blocks: dict[str, np.ndarray]) -> dict[str, float]:
    full = r2_of(yy, np.column_stack(list(blocks.values())))
    d = {"n_cards": len(yy), "R2_full": full, "R2_unexplained": 1.0 - full}
    for bname in blocks:
        d[f"R2_{bname}_alone"] = r2_of(yy, blocks[bname])
        rest = [v for k, v in blocks.items() if k != bname]
        d[f"R2_unique_{bname}"] = full - r2_of(yy, np.column_stack(rest))
    d["R2_human+scorer"] = r2_of(yy, np.column_stack([blocks["human"], blocks["scorer"]]))
    return d


def r2_decomposition(grades: Grades) -> dict[str, dict]:
    """Per model: R² of its scalar on each block alone, on all, and each block's
    unique share, on the cards where every source exists."""
    _, blocks, idx = _decomposition_blocks(grades)
    return {g: _decompose(yg[idx], blocks) for g, yg in grades.y.items()}


def _bootstrap_deltas(grades: Grades, hi: np.ndarray, n_boot: int) -> dict[str, np.ndarray]:
    """Per model but the reference: its Spearman with the human order minus the
    reference's, over ``n_boot`` paired resamples of the cards ``hi``."""
    human = grades.sources[HUMAN_SOURCE]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = {g: np.empty(n_boot) for g in grades.gens if g != REFERENCE}
    for b in range(n_boot):
        take = rng.integers(0, len(hi), len(hi))
        hh = human[hi][take]
        base = spearman(grades.y[REFERENCE][hi][take], hh)
        for g, arr in boot.items():
            arr[b] = spearman(grades.y[g][hi][take], hh) - base
    return boot


def headline_vs_human(grades: Grades, n_boot: int) -> dict:
    """Each model's Spearman with the human order, and (with the reference
    model run) a paired bootstrap over cards of its difference from the
    reference's: the same card set on both sides."""
    human = grades.sources[HUMAN_SOURCE]
    hi = np.flatnonzero(_all_finite(np.isfinite(human), grades.y.values()))
    human_rho = {g: spearman(yg[hi], human[hi]) for g, yg in grades.y.items()}
    head = {"n_cards": len(hi), "spearman_vs_human": human_rho, "vs_gen1": {}}
    if REFERENCE in grades.gens:
        for g, arr in _bootstrap_deltas(grades, hi, n_boot).items():
            head["vs_gen1"][g] = {
                "delta_spearman": human_rho[g] - human_rho[REFERENCE],
                "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
                "p_delta_gt_0": float((arr > 0).mean()),
            }
    return head


def _category_shift(d: np.ndarray, in_category: np.ndarray) -> dict:
    n = int(in_category.sum())
    return {"n": n, "mean_z_shift": float(d[in_category].mean()),
            "se": float(d[in_category].std(ddof=1) / max(1, n) ** 0.5)}


def category_shift(grades: Grades) -> dict[str, dict]:
    """Per model but the reference: its z-scored scalar minus the reference's,
    by card category. Different models have different logit scales, so only
    the standardized order is comparable."""
    if REFERENCE not in grades.gens:
        return {}
    zs = {g: (yg - yg.mean()) / yg.std() for g, yg in grades.y.items()}
    cats = grades.category
    return {g: {cat: _category_shift(zs[g] - zs[REFERENCE], cats == cat)
                for cat in sorted(set(cats))}
            for g in grades.gens if g != REFERENCE}


def attribution(grades: Grades, n_boot: int) -> dict:
    """Spearman per source, the R² decomposition, the bootstrap headline against
    the human order, and the gen-minus-gen1 shift by card category."""
    return {"spearman": spearman_table(grades), "r2_decomposition": r2_decomposition(grades),
            "headline_vs_human": headline_vs_human(grades, n_boot),
            "gen_minus_gen1_by_category_z": category_shift(grades)}


# --------------------------------------------------------------------------
# Part 4 — how much of the policy is the fixed order
# --------------------------------------------------------------------------

def static_agreement(states, scalar: dict[str, float], argmax) -> np.ndarray:
    """Per state: 1.0 when the best pack card by the context-free ``scalar`` is
    the policy's ``argmax`` pick, 0.0 when it is not, NaN when a pack card has
    no scalar."""
    agree = np.full(len(states), np.nan)
    for i, s in enumerate(states):
        vals = [scalar.get(n) for n in s.pack_names]
        if all(v is not None for v in vals):
            agree[i] = float(int(np.argmax(vals)) == argmax[i])
    return agree


def _mean_by(agree: np.ndarray, m: np.ndarray, values: np.ndarray) -> dict[int, float]:
    return {int(v): float(agree[m & (values == v)].mean()) for v in sorted(set(values.tolist()))}


def static_order(allpicks, scalar, ap_arg, gens) -> dict:
    pack_no = np.array([s.state.pack_number for s in allpicks])
    pick_no = np.array([s.state.pick_number for s in allpicks])
    static = {}
    for g in gens:
        agree = static_agreement(allpicks, scalar[g], ap_arg[g])
        m = np.isfinite(agree)
        static[g] = {
            "n_states": int(m.sum()),
            "coverage": float(m.mean()),
            "agree_overall": float(agree[m].mean()),
            "agree_by_pack": _mean_by(agree, m, pack_no),
            "agree_by_pick": _mean_by(agree, m, pick_no),
        }
    return static


# --------------------------------------------------------------------------
# The console report
# --------------------------------------------------------------------------

# The R² decomposition's rows, in print order.
R2_ROWS = ("R2_human_alone", "R2_scorer_alone", "R2_encoder_alone",
           "R2_human+scorer", "R2_full", "R2_unique_human",
           "R2_unique_scorer", "R2_unique_encoder", "R2_unexplained")


@dataclass(frozen=True)
class PickOrder:
    """What the report reads: the P1P1 states, each model's centred P1P1
    logits and per-card scalars, and the payload d2 wrote."""

    p1: list[PickSample]
    scalars: Scalars
    p1_cent: dict[str, list[np.ndarray]]
    y: dict[str, np.ndarray]
    payload: dict


def report(args: argparse.Namespace, result: PickOrder) -> None:
    gens = result.scalars.gens
    banner(f"D2 PICK ORDER — {len(result.p1)} distinct opening boosters, "
           f"{result.payload['meta']['n_sets']} sets, {len(result.scalars.cards)} cards with "
           f">= {args.min_appearances} appearances", width=72)
    print_scale(result)
    print_colour_prior(result.payload["part2_colour"], gens)
    print_attribution(result.payload["part3_attribution"], gens)
    print_static_order(args, result.payload, gens)


def print_scale(result: PickOrder) -> None:
    gens, cards = result.scalars.gens, result.scalars.cards
    print("\n--- PART 1: scale of the P1P1 order (centred logits) ---")
    print_table(["", *gens], [
        ["sd of card scalar", *(f"{result.y[g].std():.3f}" for g in gens)],
        ["sd within a booster",
         *(f"{np.mean([c.std() for c in result.p1_cent[g]]):.3f}" for g in gens)],
    ], "l" + "r" * len(gens))
    for g in gens:
        scalar = result.scalars.scalar[g]
        top = sorted(cards, key=lambda c: -scalar[c])[:5]
        bot = sorted(cards, key=lambda c: scalar[c])[:3]
        print(f"  {g:>5} top: {', '.join(top)}")
        print(f"  {g:>5} bot: {', '.join(bot)}")


def print_colour_prior(colour: dict, gens: list[str]) -> None:
    colours = COLOURS
    print("\n--- PART 2 (H6): the colour prior with nothing open yet ---")
    right = "l" + "r" * len(colours)
    print_table(["", *colours],
                [["supply share %", *(f"{colour['supply_share_pct'][c]:.1f}" for c in colours)]],
                right)
    print("\nmean centred P1P1 logit by colour identity (gold split):")
    print_table(["model", *colours],
                [[g, *(f"{colour['mean_centred_logit'][g][c]:.3f}" for c in colours)]
                 for g in gens], right)
    print("\nargmax lean, taken% - available% (percentage points):")
    print_table(["model", *colours],
                [[g, *(f"{colour['argmax_lean_pp'][g][c]:+.2f}" for c in colours)]
                 for g in gens], right)


def print_attribution(attr: dict, gens: list[str]) -> None:
    print("\n--- PART 3 (H7): where the order comes from ---")
    print_spearman(attr["spearman"], gens)
    print_decomposition(attr["r2_decomposition"], gens)
    print_headline(attr["headline_vs_human"], gens)
    print_category_shift(attr["gen_minus_gen1_by_category_z"])


def _spearman_row(name: str, pair: dict, gens: list[str]) -> list:
    cells = [pair[g].get(name) for g in gens]
    n = next((e["n"] for e in reversed(cells) if e), 0)
    return [name, *("." if e is None else f"{e['spearman']:.3f}" for e in cells), n]


def print_spearman(pair: dict, gens: list[str]) -> None:
    print("Spearman of each model's P1P1 scalar against each source:")
    names = list(SOURCES) + [f"model:{h}" for h in gens]
    print_table(["source", *gens, "n"], [_spearman_row(name, pair, gens) for name in names],
                "l" + "r" * (len(gens) + 1))


def print_decomposition(decomp: dict, gens: list[str]) -> None:
    print(f"\nR2 decomposition (n={decomp[gens[0]]['n_cards']} cards with all "
          "sources present):")
    print_table(["quantity", *gens], [[k, *(f"{decomp[g][k]:.3f}" for g in gens)]
                                      for k in R2_ROWS], "l" + "r" * len(gens))


def _headline_cells(d: dict | None) -> list[str]:
    if d is None:
        return ["", "", ""]
    return [f"{d['delta_spearman']:+.4f}",
            f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]",
            f"{d['p_delta_gt_0']:.3f}"]


def print_headline(head: dict, gens: list[str]) -> None:
    print(f"\nHEADLINE - distance to the human pick order (n={head['n_cards']} "
          "ranked cards, paired):")
    rows = [[g, f"{head['spearman_vs_human'][g]:+.4f}", *_headline_cells(head["vs_gen1"].get(g))]
            for g in gens]
    print_table(["model", "spearman vs human", "delta vs gen1", "95% CI", "P(delta > 0)"],
                rows, "lrrrr")


def print_category_shift(cat_shift: dict) -> None:
    if not cat_shift:
        return
    print("\ngen - gen1 shift in z-scored P1P1 scalar, by card category:")
    first = next(iter(cat_shift.values()))
    print_table(["category", "n", *cat_shift],
                [[cat, first[cat]["n"],
                  *(f"{cat_shift[g][cat]['mean_z_shift']:+.3f} "
                    f"+-{cat_shift[g][cat]['se']:.3f}" for g in cat_shift)]
                 for cat in sorted(first)], "lr" + "r" * len(cat_shift))


def print_static_order(args: argparse.Namespace, payload: dict, gens: list[str]) -> None:
    static = payload["part4_static_order"]
    print("\n--- PART 4 (H2): share of picks the context-free order already "
          "explains ---")
    print(f"states: {static[gens[0]]['n_states']} of {payload['meta']['part4_states']} "
          f"({args.seat_label} seats, {args.part4_drafts} drafts; "
          f"coverage {static[gens[0]]['coverage']:.3f})")
    print_table(["model", "overall", "pack1", "pack2", "pack3"],
                [[g, f"{static[g]['agree_overall']:.3f}",
                  *(f"{static[g]['agree_by_pack'][p]:.3f}" for p in (1, 2, 3))]
                 for g in gens], "lrrrr")
    print("\nby pick number:")
    picks = sorted(static[gens[0]]["agree_by_pick"])
    print_table(["model", *picks],
                [[g, *(f"{static[g]['agree_by_pick'][k]:.2f}" for k in picks)] for g in gens],
                "l" + "r" * len(picks))


# --------------------------------------------------------------------------

def main() -> int | None:
    ap = argparse.ArgumentParser()
    dpl.add_corpus_arguments(ap)
    dpl.add_agent_arguments(ap)
    dpl.add_forge_hints_argument(ap)
    dpl.add_card_values_argument(ap)
    ap.add_argument("--text-pca", type=Path, required=True,
                    help="text_pca_512.npz, written by scorer_probes/make_text_pca.py.")
    add_out_dir_argument(ap)
    ap.add_argument("--limit-drafts", type=int, default=None,
                    help="drafts to read for the P1P1 sweep (default: all)")
    ap.add_argument("--part4-drafts", type=int, default=150,
                    help="drafts for the all-picks static-order check")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--min-appearances", type=int, default=5,
                    help="boosters a card must appear in to get a scalar")
    ap.add_argument("--seat-label", default="gen4")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def build_states(args: argparse.Namespace, table: CardTable) -> StateSets:
    print("building P1P1 states ...")
    p1 = p1p1_samples(args.corpus, table, args.limit_drafts)
    print(f"  {len(p1)} distinct opening boosters, "
          f"{len({s.set_code for s in p1})} sets")

    print(f"building all-picks states for '{args.seat_label}' seats "
          f"({args.part4_drafts} drafts) ...")
    allpicks = list(iter_corpus_states(args.corpus, table, dpl.StateFilter(
        labels=[args.seat_label], limit_drafts=args.part4_drafts)))
    print(f"  {len(allpicks)} states")
    return StateSets(p1, allpicks, args.seat_label)


def _meta(args, states: StateSets, scalars: Scalars, runs: Runs) -> dict:
    return {
        "corpus": str(args.corpus),
        "n_boosters_p1p1": len(states.p1),
        "n_sets": len({s.set_code for s in states.p1}),
        "n_cards_scalar": len(scalars.cards),
        "min_appearances": args.min_appearances,
        "part4_seat_label": args.seat_label,
        "part4_drafts": args.part4_drafts,
        "part4_states": len(states.allpicks),
        "self_replay_fidelity": runs.replay,
        "checkpoints": runs.checkpoints,
        "note": "shrunk_score_play is the encoder's own training label and "
                "is NOT an independent grader; human_value = -draft_rank "
                "(Forge .rnk, lower rank = better, sign flipped).",
    }


def run(args: argparse.Namespace) -> None:
    out = args.out_dir
    models = dpl.agents(args)
    table = CardTable(args.cards_path)
    states = build_states(args, table)
    runs = run_models(table, models, states, args.batch)
    scalars = Scalars.of(runs, args.min_appearances)
    print(f"\n{len(scalars.cards)} cards with >= {args.min_appearances} appearances "
          f"(of {len(scalars.appear)} seen)")
    write_logits_csv(out, states.p1, runs.p1_cent, scalars.gens)

    colour_of = ColourResolver(args.cards_path)
    meta = card_meta(args, scalars.cards, table, colour_of)
    write_values_csv(out, scalars, meta)
    grades = Grades.of(scalars, meta)

    payload = {
        "meta": _meta(args, states, scalars, runs),
        "part2_colour": colour_prior(states.p1, runs.p1_cent, scalars.gens, colour_of),
        "part3_attribution": attribution(grades, args.bootstrap),
        "part4_static_order": static_order(states.allpicks, runs.scalar, runs.ap_arg,
                                           scalars.gens),
    }
    write_json(out / OUTPUT, payload)

    report(args, PickOrder(states.p1, scalars, runs.p1_cent, grades.y, payload))
    print(f"\nwrote {out / OUTPUT}")
    print(f"wrote {out / VALUES}")
    print(f"wrote {out / LOGITS}")


if __name__ == "__main__":
    sys.exit(main())
