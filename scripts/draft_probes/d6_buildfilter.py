"""D6 — where in a pack did the reinforcement learning actually move the policy?

`deck_score` is computed on a *built* 40-card deck, so a card that does not make
the drafter's best 23 nonland cards contributes exactly zero to the reward. The gradient
therefore had nothing to say about the bottom of a pack. If the policy learned
the reward's shape, the gen-4 − gen-1 logit residual should be a threshold
function: large among cards that can plausibly make a deck, ≈ 0 among cards that
cannot. If instead the residual is flat across card quality, the update moved
everything uniformly — which is what a norm-clipped step carrying one trajectory-
wide advantage would do.

Both models are run on the **same** states (the gen-4 drafters' recorded picks), and
every logit is centred within its state, because the policy head is invariant to
a per-state constant.

Cards are ranked inside their own pack by three graders, and the residual is read
against each:

- **human draft rank** — Forge's bundled pick-order file, exogenous to all three
  models and the only grader that is itself a pick order;
- **`shrunk_play_score`** — the encoder's own training label, reported because
  the prior studies use it, and flagged as circular;
- **the drafter's eventual colours** — on-lane cards are the ones that could reach
  the deck at all.

Usage
-----
    python scripts/draft_probes/d6_buildfilter.py --limit-drafts 200
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.corpora import card_column
from _lib.jsonio import write_json
from _lib.markdown import num, print_table
from _lib.probe_run import add_out_dir_argument, run_probe
from draft_corpus_common import ColourResolver, play_score
from draft_probes import probe_lib as dpl
from draft_probes.probe_lib import (
    CardTable,
    PickSample,
    deck_lane,
    iter_corpus_records,
    iter_corpus_states,
    iter_runners,
)
from draft_probes.probe_lib import centred as centred_logits

# What this script writes into --out-dir.
OUTPUT = "d6_buildfilter.json"
# A pack is graded only when the grader knows at least this many of its cards.
MIN_KNOWN = 4
# The within-pack percentile bins, best card at 1.0 (the last edge is past 1.0
# so the best card falls in the top bin).
QUALITY_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
# A (pack, pick) cell enters the position profile only with this many cards.
MIN_PICK_CELL = 50
# The model-pair residuals, by column: gen-4 − gen-1, gen-4 − gen-3, gen-3 −
# gen-1, and gen-4 − its sibling (the noise floor).
RESIDUALS = {"d41": ("gen4", "gen1"), "d43": ("gen4", "gen3"),
             "d31": ("gen3", "gen1"), "sib": ("gen4", "gen4b")}


@dataclass(frozen=True)
class Grader:
    """A within-pack card grader: its name in the output, its per-card value,
    and which way is better."""

    name: str
    values: dict[str, float]
    higher_is_better: bool

    def percentiles(self, pack_names: list[str]) -> np.ndarray | None:
        """Each pack card's rank within the pack, 1.0 = best card present and
        NaN where the grader has no value; None when it knows too few cards."""
        vals = np.array([self.values.get(nm, np.nan) for nm in pack_names], dtype=float)
        known = np.isfinite(vals)
        if known.sum() < MIN_KNOWN:
            return None
        order = rankdata(-vals[known] if self.higher_is_better else vals[known],
                         method="ordinal")
        pctl = np.full(len(vals), np.nan)
        pctl[known] = 1.0 - (order - 1) / max(1, known.sum() - 1)
        return pctl


def main() -> int | None:
    ap = argparse.ArgumentParser()
    dpl.add_corpus_arguments(ap)
    dpl.add_agent_arguments(ap)
    dpl.add_forge_hints_argument(ap)
    dpl.add_winnability_labels_argument(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--limit-drafts", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def graders(args: argparse.Namespace) -> list[Grader]:
    """Forge's human pick order (lower is earlier) and the winnability label."""
    rank = card_column(args.forge_hints, "draft_rank")
    play = play_score(args.winnability_labels) if args.winnability_labels.exists() else {}
    print(f"graders: draft_rank {len(rank)} cards, shrunk_play_score {len(play)}")
    return [Grader("human", rank, higher_is_better=False),
            Grader("play", play, higher_is_better=True)]


DrafterKey = tuple[str, int]


def drafter_lanes(args: argparse.Namespace, colours: ColourResolver) -> dict[DrafterKey, frozenset]:
    """Each built deck's two colours, by (draft, drafter)."""
    return {(rec.draft_id, i): deck_lane(drafter.deck, colours)
            for rec in iter_corpus_records(args.corpus, args.limit_drafts)
            for i, drafter in enumerate(rec.drafters) if drafter.deck}


@dataclass(frozen=True)
class GradedPack:
    """One state (``k``-th of the run) as one grader ranks its pack, with the
    lane its drafter ends up in."""

    k: int
    sample: PickSample
    grader: str
    pctl: np.ndarray
    lane: frozenset


@dataclass(frozen=True)
class CardRows:
    """What each (state, card, grader) record is built from."""

    centred: dict[str, list[np.ndarray]]
    lanes: dict[DrafterKey, frozenset]
    colours: ColourResolver

    def of_state(self, k: int, s: PickSample, grader: Grader) -> list[dict]:
        pctl = grader.percentiles(s.pack_names)
        if pctl is None:
            return []
        pack = GradedPack(k, s, grader.name, pctl,
                          self.lanes.get((s.draft_id, s.seat), frozenset()))
        return [self._row(pack, j) for j in range(len(s.pack_names)) if not np.isnan(pctl[j])]

    def _row(self, pack: GradedPack, j: int) -> dict:
        k, s = pack.k, pack.sample
        ids = self.colours(s.pack_names[j])
        residuals = {col: float(self.centred[a][k][j] - self.centred[b][k][j])
                     for col, (a, b) in RESIDUALS.items()}
        return {"grader": pack.grader, "pack": s.state.pack_number,
                "pick": s.state.pick_number, "pctl": float(pack.pctl[j]),
                "on_lane": bool(not ids or ids <= pack.lane),
                **residuals, "g4": float(self.centred["gen4"][k][j])}


def _sd(v) -> float:
    return float(np.std(v))


def quality_rows(sub: pd.DataFrame) -> list[dict]:
    """The residual by within-pack percentile bin."""
    bins = pd.cut(sub["pctl"], QUALITY_BINS, right=False)
    quality = sub.groupby(bins, observed=True).agg(
        n=("pctl", "size"), abs_d41=("abs_d41", "mean"), abs_d31=("abs_d31", "mean"),
        abs_sib=("abs_sib", "mean"), mean_d41=("d41", "mean"),
        sd_g4=("g4", _sd))
    return [{"pctl_lo": iv.left, "pctl_hi": iv.right, **r}
            for iv, r in zip(quality.index, quality.to_dict("records"))]


def lane_rows(sub: pd.DataFrame) -> list[dict]:
    """The residual on and off the drafter's eventual lane, on-lane first."""
    lane = sub.groupby("on_lane").agg(n=("d41", "size"), abs_d41=("abs_d41", "mean"),
                                      mean_d41=("d41", "mean"))
    return [{"on_lane": bool(on), **r}
            for on, r in sorted(lane.to_dict("index").items(), reverse=True)]


def _ratio(r: dict) -> float:
    return r["abs_d41"] / r["abs_sib"] if r["abs_sib"] > 0 else float("nan")


def print_grader(grader: str, table_rows: list[dict], lanes: list[dict]) -> None:
    print(f"\n=== residual by within-pack quality ({grader} grader) ===")
    print_table(["pctl", "n", "|g4-g1|", "|g3-g1|", "|sibling|", "ratio", "g4-g1",
                 "sd(g4)"],
                [[f"{r['pctl_lo']:.1f}-{r['pctl_hi']:.1f}", r["n"], num(r["abs_d41"], 3),
                  num(r["abs_d31"], 3), num(r["abs_sib"], 3), num(_ratio(r), 2),
                  num(r["mean_d41"], 3), num(r["sd_g4"], 3)] for r in table_rows],
                "l" + "r" * 7)
    print("  by lane: " + ", ".join(
        f"{'on' if r['on_lane'] else 'off'}-lane abs={r['abs_d41']:.3f} "
        f"(mean {r['mean_d41']:+.3f}, n={r['n']})" for r in lanes))


def pick_rows(cards: pd.DataFrame) -> list[dict]:
    """The same residual by position in the draft — the leverage profile at
    card level — on the human grader's cards."""
    human = cards[cards["grader"] == "human"]
    cells = human.groupby(["pick", "pack"]).agg(
        n=("d41", "size"), abs_d41=("abs_d41", "mean"), abs_d31=("abs_d31", "mean"),
        abs_sib=("abs_sib", "mean")).to_dict("index")
    return [{"pack": int(pn), "pick": int(pk), **r}
            for (pk, pn), r in cells.items() if r["n"] >= MIN_PICK_CELL]


def _pick_cell(r: dict) -> str:
    """``pick:ratio`` of the gen-4 − gen-1 residual over the sibling floor."""
    if r["abs_sib"] > 0:
        return f"{r['pick']}:{r['abs_d41'] / r['abs_sib']:.2f}"
    return f"{r['pick']}:-"


def print_by_pick(by_pick: list[dict]) -> None:
    print("\n=== residual size by position in the draft "
          "(gen4-gen1 over the sibling floor) ===")
    for pn in (1, 2, 3):
        print(f"  pack {pn}: " + " ".join(_pick_cell(r) for r in by_pick if r["pack"] == pn))


def report(cards: pd.DataFrame) -> dict:
    """Per grader the residual by quality and by lane, then by pick; printed as
    it is computed."""
    out = {}
    for grader in ("human", "play"):
        sub = cards[cards["grader"] == grader]
        if sub.empty:
            continue
        out[grader] = {"by_quality": quality_rows(sub), "by_lane": lane_rows(sub)}
        print_grader(grader, out[grader]["by_quality"], out[grader]["by_lane"])
    out["by_pick"] = pick_rows(cards)
    print_by_pick(out["by_pick"])
    return out


def run(args: argparse.Namespace) -> None:
    table = CardTable(args.cards_path)
    colours = ColourResolver(args.cards_path)
    grading = graders(args)
    lanes = drafter_lanes(args, colours)

    samples = list(iter_corpus_states(args.corpus, table, dpl.StateFilter(
        labels=["gen4"], limit_drafts=args.limit_drafts)))
    print(f"{len(samples)} states")

    centred = {gen: centred_logits(runner.logits(samples))
               for gen, runner in iter_runners(table, args.batch, dpl.agents(args))}

    # Per (state, card) records: the residual and each grader's within-pack rank.
    build = CardRows(centred, lanes, colours)
    rows = [row for k, s in enumerate(samples) for grader in grading
            for row in build.of_state(k, s, grader)]
    print(f"{len(rows)} (state, card, grader) records")
    cards = pd.DataFrame(rows)
    for col in ("d41", "d31", "sib"):
        cards[f"abs_{col}"] = cards[col].abs()

    write_json(args.out_dir / OUTPUT, {"n_states": len(samples), "report": report(cards)})
    print(f"\nwrote {args.out_dir / OUTPUT}")


if __name__ == "__main__":
    sys.exit(main())
