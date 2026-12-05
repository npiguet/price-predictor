"""D10 — does the reward the agent optimises already carry the colour lean?

`d2_pickorder.py` establishes that gen-4 opens the draft with a standing colour
preference gen-1 does not have, so the preference arrives with the reinforcement
learning. It does not say where in the reinforcement learning. The only signal
online GRPO carries is the scorer's deck score, made pod-relative by subtracting
the mean of the other drafters, so if that reward pays differently for different
colours the policy would grow the lean without anything else teaching it.

The corpus answers this without running a model. Every drafter of every recorded
draft carries both its finished deck and the scorer's score for it, which is the
reward term itself. Regressing the leave-one-out-centred score on the deck's
five colour shares prices each colour in the units the policy was trained in.

Two confounds have to be cleared before the coefficients mean anything.

Colour share is chosen, not assigned: a drafter that ends up in red may be a drafter
that was cut off and drafted a weak pool. The deck's own card quality is
therefore entered as a control, using two yardsticks that were built without
reference to each other — the winnability label the encoder trains on
(``shrunk_play_score``) and the scorer's own causal swap value (``v_swap``),
both columns of ``--card-values`` (``t2_card_values.csv``). A colour premium
that survives both is the scorer pricing the colour rather than the cards.

The stronger drafter also picks the colours it likes, so a premium measured over
the pooled corpus could be gen-4's skill showing up as its colours. The
regression is therefore repeated inside each drafting agent separately. Gen-1
and `forge-full` draft red-heavy decks and gen-4 drafts white-green ones, so a
premium of the same size in all three cannot be about who drafted the deck.

Feeds "The colour preference comes from Forge's games, not from the drafter" in
``experiments/2026-08-29-draft-agent-behaviour.md``.

Usage
-----
Run after ``d2_pickorder.py``, whose ``d2_p1p1_values.csv`` is
``--p1p1-values``, and before ``d11_winratecolour.py``, which reads this
script's ``d10_rewardcolour.json``::

    python scripts/draft_probes/d10_rewardcolour.py --corpus DRAFTS
        --cards-path CARDS --card-values T2_CARD_VALUES
        --p1p1-values RUN/d2_p1p1_values.csv --out-dir RUN
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.corpora import card_column
from _lib.csvio import read_csv
from _lib.jsonio import write_json
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import ols, spearman
from draft_corpus_common import ColourResolver
from draft_probes import probe_lib as dpl
from draft_probes.probe_lib import (
    colours_best_first,
    deck_colour_shares,
    iter_corpus_records,
    wg_ur,
)

from draft.domain.draft_geometry import Drafter
from price_predictor.domain.value_objects import WUBRG

COLOURS = WUBRG
# What this script writes into --out-dir.
OUTPUT = "d10_rewardcolour.json"
# The fit whose colour coefficients are the reward's colour prices.
REWARD_FIT = "colour only"
# A drafter enters only when its deck holds this many coloured cards, and this many
# cards graded by each of the two quality yardsticks.
MIN_GRADED_CARDS = 10
# The per-agent regression runs only for an agent with this many scored drafters.
MIN_AGENT_DRAFTERS = 200
# The card-quality controls entered beside the colour shares, by fit label.
CONTROLS = (
    (REWARD_FIT, ()),
    ("+ winnability label", ("q",)),
    ("+ swap value", ("v",)),
    ("+ both", ("q", "v")),
)
# The policies whose P1P1 values d2 writes, as ``p1p1_<agent>`` columns.
P1P1_AGENTS = ("gen1", "gen3", "gen4", "gen4b")


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    dpl.add_corpus_arguments(ap)
    dpl.add_card_values_argument(ap)
    ap.add_argument("--p1p1-values", type=Path, required=True,
                    help="d2_p1p1_values.csv, written by d2_pickorder.py "
                         "(its P1P1 rows are skipped when the file is absent).")
    add_out_dir_argument(ap)
    ap.add_argument("--limit-drafts", type=int, default=0,
                    help="stop once this many drafts have a scored drafter (0: read them all)")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


@dataclass(frozen=True)
class ScoredDrafter:
    """One drafter's deck score, its colour shares and its mean card quality."""

    agent: str
    score: float
    frac: list[float]
    q: float
    v: float


@dataclass(frozen=True)
class DeckGraders:
    """The deck's colours, and its cards' two quality yardsticks."""

    colours: ColourResolver
    quality: dict[str, float]
    swap: dict[str, float]

    @classmethod
    def read(cls, cards_path: Path, card_values: Path) -> DeckGraders:
        return cls(ColourResolver(cards_path), card_column(card_values, "shrunk_play_score"),
                   card_column(card_values, "v_swap"))

    def score(self, drafter: Drafter) -> ScoredDrafter | None:
        """The drafter's row; None for a failed build (no deck, no reward) or a deck
        with too few coloured or graded cards."""
        if drafter.deck_score is None or not drafter.deck:
            return None
        frac, n = deck_colour_shares(drafter.deck, self.colours)
        qs = [self.quality[name] for name in drafter.deck if name in self.quality]
        vs = [self.swap[name] for name in drafter.deck if name in self.swap]
        if min(n, len(qs), len(vs)) < MIN_GRADED_CARDS:
            return None
        return ScoredDrafter(drafter.agent, float(drafter.deck_score), frac.tolist(),
                          sum(qs) / len(qs), sum(vs) / len(vs))


def read_pods(corpus: Path, graders: DeckGraders, limit: int) -> dict[str, list[ScoredDrafter]]:
    """The scored drafters of each draft, ``draft_id -> drafters``, stopping once
    ``limit`` drafts have one (0: every draft)."""
    pods: dict[str, list[ScoredDrafter]] = defaultdict(list)
    for rec in iter_corpus_records(corpus):
        if limit and len(pods) >= limit:
            break
        scored = [row for row in map(graders.score, rec.drafters) if row is not None]
        if scored:
            pods[rec.draft_id].extend(scored)
    return pods


@dataclass(frozen=True)
class Design:
    """The regression inputs: each drafter's pod-relative reward ``y``, colour
    shares ``C`` and standardised card qualities ``q`` and ``v``."""

    agents: list[str]
    y: np.ndarray
    C: np.ndarray
    q: np.ndarray
    v: np.ndarray
    pods: int

    @classmethod
    def of(cls, pods: dict[str, list[ScoredDrafter]]) -> Design:
        by_pod = pod_relative(pods)
        drafters = [drafter for pod in by_pod for drafter, _ in pod]
        return cls(agents=_column(drafters, "agent"),
                   y=np.array([reward for pod in by_pod for _, reward in pod]),
                   C=np.stack([np.array(frac) for frac in _column(drafters, "frac")]),
                   q=_standardised(_column(drafters, "q")),
                   v=_standardised(_column(drafters, "v")), pods=len(by_pod))

    def controls(self, names: Sequence[str]) -> np.ndarray:
        """The colour shares with the named quality columns beside them."""
        return np.column_stack([self.C, *(getattr(self, n) for n in names)]) if names else self.C


def pod_relative(pods: dict[str, list[ScoredDrafter]]) -> list[list[tuple[ScoredDrafter, float]]]:
    """Per pod with at least two scored drafters, each drafter beside its reward
    centred on the mean of the *other* drafters, as the reward is.

    Unlike ``draft_training_common.leave_one_out_rewards``, the baseline is
    over the drafters this probe keeps: a deck with too few graded cards leaves
    its pod's baseline as well as the regression.
    """
    return [list(zip(drafters, _leave_one_out(drafters)))
            for drafters in pods.values() if len(drafters) >= 2]


def _column(drafters: list[ScoredDrafter], field: str) -> list:
    return [getattr(drafter, field) for drafter in drafters]


def _standardised(values: list[float]) -> np.ndarray:
    x = np.array(values)
    return (x - x.mean()) / x.std()


def _leave_one_out(drafters: list[ScoredDrafter]) -> list[float]:
    total = sum(s.score for s in drafters)
    k = len(drafters)
    return [s.score - (total - s.score) / (k - 1) for s in drafters]


def control_fits(design: Design) -> dict[str, dict]:
    """The reward on the colour shares, under each set of quality controls."""
    fits = {}
    for label, names in CONTROLS:
        fit = ols(design.controls(names), design.y)
        fits[label] = {"beta": fit.beta.tolist(), "se": fit.se.tolist(), "r2": fit.r2,
                       "names": list(COLOURS) + list(names), "wg_ur": wg_ur(fit.beta)}
    return fits


def agent_masks(design: Design) -> dict[str, np.ndarray]:
    """Each drafting agent's drafters, the agent with the most drafters first, for
    every agent with enough of them."""
    counts = {a: design.agents.count(a) for a in set(design.agents) if a}
    masks = {a: np.array([b == a for b in design.agents])
             for a in sorted(counts, key=lambda a: (-counts[a], a))}
    return {a: sel for a, sel in masks.items() if sel.sum() >= MIN_AGENT_DRAFTERS}


def per_agent_fits(design: Design, masks: dict[str, np.ndarray]) -> dict[str, dict]:
    """The both-controls regression inside each agent's own decks."""
    out = {}
    for a, sel in masks.items():
        fit = ols(np.column_stack([design.C[sel], design.q[sel], design.v[sel]]), design.y[sel])
        out[a] = {"n": int(sel.sum()), "beta": fit.beta.tolist(), "se": fit.se.tolist(),
                  "wg_ur": wg_ur(fit.beta), "share": design.C[sel].mean(0).tolist()}
    return out


def p1p1_colour_means(p1p1_values: Path) -> dict[str, list[float]]:
    """Each policy's mean P1P1 value of the cards of each colour, from d2's
    table; empty when the table is absent."""
    if not p1p1_values.exists():
        return {}
    p1 = read_csv(p1p1_values)
    header = p1[0] if p1 else {}
    return {gen: [_colour_mean(p1, f"p1p1_{gen}", c) for c in COLOURS]
            for gen in P1P1_AGENTS if f"p1p1_{gen}" in header}


def _colour_mean(rows: Iterable[dict], key: str, colour: str) -> float:
    vals = [float(r[key]) for r in rows if r["colours"] and colour in r["colours"] and r[key]]
    return float(np.mean(vals)) if vals else float("nan")


def print_fits(fits: dict[str, dict]) -> None:
    print("\n=== reward paid per unit of deck colour share ===")
    for label, fit in fits.items():
        beta, se, names = fit["beta"], fit["se"], fit["names"]
        print(f"  {label:18s} "
              + " ".join(f"{n}{beta[i]:+7.3f}" for i, n in enumerate(names))
              + f"   WG-UR {wg_ur(beta):+.3f}  R2 {fit['r2']:.3f}")
        print(f"  {'':18s} "
              + " ".join(f"{' ' * len(n)}({se[i]:.3f})" for i, n in enumerate(names)))
    base = fits[REWARD_FIT]["wg_ur"]
    print(f"  premium retained: label {fits['+ winnability label']['wg_ur'] / base:.0%},"
          f" swap {fits['+ swap value']['wg_ur'] / base:.0%},"
          f" both {fits['+ both']['wg_ur'] / base:.0%}")


def print_per_agent(design: Design, masks: dict[str, np.ndarray],
                    per_agent: dict[str, dict]) -> None:
    print("\n=== the same premium inside each drafting agent's own decks ===")
    for a, sel in masks.items():
        beta = per_agent[a]["beta"]
        print(f"  {a:12s} n={int(sel.sum()):5d}  "
              + " ".join(f"{c}{beta[i]:+7.3f}" for i, c in enumerate(COLOURS))
              + f"   WG-UR {wg_ur(beta):+.3f}   drafted share "
              + " ".join(f"{c}{design.C[sel, i].mean():.2f}" for i, c in enumerate(COLOURS)))


def colour_order(beta: list[float], means: dict[str, list[float]]) -> dict[str, list[str]]:
    """The reward's colours and each policy's opening colours, best first."""
    return {"reward": colours_best_first(beta),
            **{gen: colours_best_first(per) for gen, per in means.items()}}


def print_colour_order(ordering: dict[str, list[str]], beta: list[float],
                       means: dict[str, list[float]]) -> None:
    """The P1P1 scalars come from d2; gen-1 is the control that never saw the reward."""
    print("\n=== colour order: the reward, then each policy's opening pick ===")
    print(f"  {'reward':12s} " + " > ".join(ordering["reward"]))
    for gen, per in means.items():
        print(f"  {gen:12s} " + " > ".join(ordering[gen])
              + f"    (rank corr with reward {spearman(np.array(per), beta):+.2f})")


def run(args: argparse.Namespace) -> None:
    graders = DeckGraders.read(args.cards_path, args.card_values)
    print(f"card controls: winnability label {len(graders.quality)}, "
          f"swap value {len(graders.swap)}")
    design = Design.of(read_pods(args.corpus, graders, args.limit_drafts))
    print(f"{len(design.y)} scored drafters in {design.pods} pods, mean pod size "
          f"{len(design.y) / max(1, design.pods):.1f}")
    print(f"reward sd {design.y.std():.3f}; mean colour share "
          + " ".join(f"{c}{design.C[:, i].mean():.3f}" for i, c in enumerate(COLOURS)))

    fits = control_fits(design)
    print_fits(fits)
    masks = agent_masks(design)
    per_agent = per_agent_fits(design, masks)
    print_per_agent(design, masks, per_agent)

    # Does the reward's colour ordering match the policy's opening ranking?
    beta = fits[REWARD_FIT]["beta"]
    means = p1p1_colour_means(args.p1p1_values)
    ordering = colour_order(beta, means) if args.p1p1_values.exists() else {}
    if ordering:
        print_colour_order(ordering, beta, means)

    write_json(args.out_dir / OUTPUT,
               {"n_drafters": len(design.y), "reward_sd": float(design.y.std()),
                "fits": fits, "per_agent": per_agent,
                "colour_order": ordering, "p1p1_colour_mean": means})
    print(f"\nwrote {args.out_dir / OUTPUT}")


if __name__ == "__main__":
    sys.exit(main())
