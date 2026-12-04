"""D11 — is the colour lean already in the games Forge played against itself?

`d10_rewardcolour.py` puts the lean in the scorer's deck score. The scorer was
fitted to match outcomes, and the encoder to winnability labels from the same
games, so a lean in the reward could be a lean in the corpus underneath it. If
it is, the lean is not any model's: it is a property of Forge's own game
simulation, and every model in the stack has distilled it faithfully.

Two levels of the sealed self-play corpus are read.

The deck level is decisive, and mirrors D10 exactly with a real result in place
of the scorer's estimate. Every row of ``--matches``
(``match-outcomes-bo1-embedding.txt``) is one game between two sealed decks
built from the same set. Regressing the A-wins indicator on the difference in
the two decks' colour shares asks whether white and green decks actually beat
blue and red ones when Forge pilots them. Because the regressor is a difference
between two decks of one match, set, format and build method difference out of
every row that shares them.

The card level is ``--winnability-labels`` (``winnability-labels.txt``), the table the
encoder trains on. Its raw columns are counts of games won and lost with the
card in the deck, so a colour lean there needs no model at all to be visible.

Two confounds are handled. Deck-building method is entered as a fixed effect and
the same-method subset is reported beside it, because `random` and `forge-best`
decks differ in strength and could differ in colour. Card quality is controlled
with Forge's bundled human `draft_rank`, which is the only grader in the project
that was not itself fitted to this corpus — the winnability label and the scorer's
swap value both were, and using either here would be circular.

Feeds "The colour preference comes from Forge's games, not from the drafter" in
``experiments/2026-08-29-draft-agent-behaviour.md``.

Usage
-----
Run after ``d10_rewardcolour.py``, whose ``d10_rewardcolour.json`` is
``--reward-colour``::

    python scripts/draft_probes/d11_winratecolour.py --cards-path CARDS
        --forge-hints FORGE_HINTS --winnability-labels WINNABILITY_LABELS --matches MATCHES
        --reward-colour RUN/d10_rewardcolour.json --stride 4 --out-dir RUN
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.corpora import MatchOutcome, card_column, iter_matches, load_winnability_labels
from _lib.jsonio import read_json, write_json
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import ols, spearman
from draft_corpus_common import ColourResolver
from draft_probes import d10_rewardcolour as d10
from draft_probes import probe_lib as dpl
from draft_probes.probe_lib import colours_best_first, deck_colour_shares, wg_ur

from price_predictor.domain.value_objects import WUBRG

COLOURS = WUBRG
# What this script writes into --out-dir.
OUTPUT = "d11_winratecolour.json"
# The card level reads the cards with at least this many games in a deck.
MIN_CARD_GAMES = 50
# A deck enters only with this many coloured cards and this many Forge-ranked ones.
MIN_DECK_CARDS = 10
# The deck-level fits: the regressor blocks side by side, and whether the fit
# keeps only games between two decks of one build method.
FITS = (
    ("colour only", ("colour",), False),
    ("+ method pair", ("colour", "method"), False),
    ("+ Forge draft rank", ("colour", "method", "rank"), False),
    ("same-method games only", ("colour", "rank"), True),
)
# The fit whose colour coefficients are the games' order in the chain.
CHAIN_FIT = "+ Forge draft rank"


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    dpl.add_cards_argument(ap)
    dpl.add_forge_hints_argument(ap)
    dpl.add_winnability_labels_argument(ap)
    ap.add_argument("--matches", type=Path, required=True,
                    help="match-outcomes-bo1-embedding.txt, the bo1 match corpus.")
    ap.add_argument("--reward-colour", type=Path, required=True,
                    help="d10_rewardcolour.json, written by d10_rewardcolour.py "
                         "(its reward row is left out when the file is absent).")
    add_out_dir_argument(ap)
    ap.add_argument("--stride", type=int, default=4,
                    help="keep every Nth well-formed match; the file is ordered by run, "
                         "so a stride samples every set rather than the first few")
    ap.add_argument("--max-matches", type=int, default=0,
                    help="stop after keeping this many games (0: no limit)")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def order_agreement(games: list[str], reward: list[str]) -> str:
    """One sentence on where two best-first colour orders agree and differ.

    It names the colours both put on top, then either the one pair of colours
    the reward swaps or both orders of the rest.
    """
    if games == reward:
        return "the games and the reward rank the colours in the same order."
    differ = [i for i, (g, r) in enumerate(zip(games, reward)) if g != r]
    first, last = differ[0], differ[-1]
    agreed = _agreed_top(games[:first])
    if len(differ) == 2 and (games[first], games[last]) == (reward[last], reward[first]):
        at = (" at the bottom" if last - first == 1 and last == len(games) - 1
              else f" (places {first + 1} and {last + 1})")
        return f"the games and the reward{agreed} swap {games[first]} and {games[last]}{at}."
    rest = "the rest" if first else "the colours"
    return (f"the games and the reward{agreed} order {rest} differently:"
            f" {' > '.join(games[first:])} in the games, {' > '.join(reward[first:])}"
            " in the reward.")


def _agreed_top(top: list[str]) -> str:
    """The clause naming the colours both orders put on top; empty for none."""
    if not top:
        return ""
    what = "colour" if len(top) == 1 else f"{len(top)} colours"
    return f" agree on the top {what} ({' > '.join(top)}) and"


@dataclass
class CardTally:
    """Win rates by colour over cards: each card's own rate under each of its
    colours, and its games split evenly across its colours for the pooled rate."""

    per: dict[str, list[float]] = field(default_factory=lambda: {c: [] for c in COLOURS})
    wins: Counter[str] = field(default_factory=Counter)
    losses: Counter[str] = field(default_factory=Counter)
    n_cards: int = 0

    def add(self, ids: frozenset, w: int, lo: int) -> None:
        if not ids:
            return
        self.n_cards += 1
        for c in ids:
            self.per[c].append(w / (w + lo))
            self.wins[c] += w / len(ids)
            self.losses[c] += lo / len(ids)

    def summary(self) -> dict:
        mean = {c: float(np.mean(self.per[c])) if self.per[c] else None for c in COLOURS}
        return {
            "n_cards": self.n_cards,
            "mean_card_win_rate": mean,
            "pooled_win_rate": {c: self._pooled(c) for c in COLOURS},
            "n_per_colour": {c: len(self.per[c]) for c in COLOURS},
            "wg_ur": wg_ur([mean[c] for c in COLOURS]),
        }

    def _pooled(self, c: str) -> float | None:
        return self.wins[c] / (self.wins[c] + self.losses[c]) if self.wins[c] else None


def card_level(colours: ColourResolver, winnability_labels: Path) -> dict:
    """Raw win rate by colour, straight off the encoder's training table."""
    tally = CardTally()
    labels = load_winnability_labels(winnability_labels, min_in_deck=MIN_CARD_GAMES)
    for name, row in labels.items():
        tally.add(colours(name), row["wins_when_in_deck"], row["losses_when_in_deck"])
    return tally.summary()


def print_card_level(out: dict) -> None:
    m = out["mean_card_win_rate"]
    print("\n=== card level: win rate of games with the card in the deck ===")
    print("  " + "  ".join(f"{c} {m[c]:.4f} (n={out['n_per_colour'][c]})" for c in COLOURS))
    print(f"  WG - UR: {out['wg_ur']:+.4f} over {out['n_cards']} cards with "
          f"{MIN_CARD_GAMES}+ games")


@dataclass(frozen=True)
class GameRow:
    """One kept game: the decks' set and build methods, deck A's colour-share
    and mean-rank advantage over deck B, and whether A won."""

    set_code: str
    method_a: str
    method_b: str
    colour_gap: np.ndarray
    rank_gap: float
    a_won: float


@dataclass(frozen=True)
class DeckGrader:
    """A deck's colour shares and its mean Forge draft rank."""

    colours: ColourResolver
    rank: dict[str, float]

    def vector(self, names: Sequence[str]) -> tuple[np.ndarray, float, int] | None:
        """Colour shares, mean rank and coloured-card count; None for a deck
        with too few coloured or ranked cards."""
        frac, n = deck_colour_shares(names, self.colours)
        ranks = [self.rank[nm] for nm in names if nm in self.rank]
        if n < MIN_DECK_CARDS or len(ranks) < MIN_DECK_CARDS:
            return None
        return frac, sum(ranks) / len(ranks), n

    def row(self, m: MatchOutcome) -> GameRow | None:
        """The game's row; None when a deck does not qualify or no game was played.

        Both decks are graded before either is checked, so the colour resolver
        sees every card of a strided match.
        """
        a = self.vector(m.deck_a.cards)
        b = self.vector(m.deck_b.cards)
        if None in (a, b) or not m.games:
            return None
        # Bo1: the first game is the match.
        return GameRow(m.set_code, m.method_a, m.method_b, a[0] - b[0], a[1] - b[1],
                       1.0 if m.games[0] == "A" else 0.0)


@dataclass
class GameScan:
    """Every ``stride``-th match, graded, until ``max_matches`` games are kept."""

    grader: DeckGrader
    stride: int
    max_matches: int
    rows: list[GameRow] = field(default_factory=list)
    seen: int = 0

    def read(self, matches: Iterable[MatchOutcome]) -> None:
        for m in matches:
            self.seen += 1
            if self.seen % self.stride == 0:
                self._take(m)
                if self.max_matches and len(self.rows) >= self.max_matches:
                    break

    def _take(self, m: MatchOutcome) -> None:
        row = self.grader.row(m)
        if row is not None:
            self.rows.append(row)


@dataclass(frozen=True)
class GameDesign:
    """The deck-level regression inputs over the kept games."""

    y: np.ndarray
    colour: np.ndarray
    rank: np.ndarray
    method: np.ndarray
    pairs: list[tuple[str, str]]
    same: np.ndarray

    @classmethod
    def of(cls, rows: list[GameRow]) -> GameDesign:
        dq = np.array([r.rank_gap for r in rows])
        method, pairs = method_effects(rows)
        return cls(y=np.array([r.a_won for r in rows]),
                   colour=np.stack([r.colour_gap for r in rows]),
                   rank=dq / dq.std(), method=method, pairs=pairs,
                   same=np.array([r.method_a == r.method_b for r in rows]))

    def fit(self, blocks: Sequence[str], same_only: bool) -> dict:
        """One deck-level fit: its colour coefficients and their errors, and the
        rank coefficient when the rank is entered."""
        X = (self.colour if blocks == ("colour",)
             else np.column_stack([getattr(self, b) for b in blocks]))
        X, y = (X[self.same], self.y[self.same]) if same_only else (X, self.y)
        fit = ols(X, y)
        return {"beta": fit.beta[:len(COLOURS)].tolist(), "se": fit.se[:len(COLOURS)].tolist(),
                "wg_ur": wg_ur(fit.beta), "n": int(len(y)),
                "rank_col": float(fit.beta[-1]) if "rank" in blocks else None}


def method_effects(rows: list[GameRow]) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Build-method fixed effects: one column per unordered method pair, signed
    +1 when A holds the first method and -1 when it holds the second (0 for a
    same-method game), so a pair with a systematically stronger builder cannot
    leak into the colours."""
    pairs = sorted({_method_pair(r) for r in rows})
    idx = {p: i for i, p in enumerate(pairs)}
    M = np.zeros((len(rows), len(pairs)))
    for i, r in enumerate(rows):
        p = _method_pair(r)
        M[i, idx[p]] = _method_sign(r, p)
    return M, pairs


def _method_pair(r: GameRow) -> tuple[str, str]:
    return tuple(sorted((r.method_a, r.method_b)))


def _method_sign(r: GameRow, pair: tuple[str, str]) -> float:
    if r.method_a == r.method_b:
        return 0.0
    return 1.0 if r.method_a == pair[0] else -1.0


def deck_level_fits(design: GameDesign) -> dict[str, dict]:
    return {label: design.fit(blocks, same_only) for label, blocks, same_only in FITS}


def print_deck_level(design: GameDesign, fits: dict[str, dict]) -> None:
    print(f"A-win rate {design.y.mean():.4f}; mean |colour share gap| "
          + " ".join(f"{c}{np.abs(design.colour[:, i]).mean():.3f}"
                     for i, c in enumerate(COLOURS)))
    print(f"{len(design.pairs)} build-method pairs")
    print("\n=== deck level: P(A wins) per unit of colour-share advantage ===")
    for label, fit in fits.items():
        beta, se = fit["beta"], fit["se"]
        print(f"  {label:24s} n={fit['n']:7d}  "
              + " ".join(f"{c}{beta[i]:+7.4f}" for i, c in enumerate(COLOURS))
              + f"   WG-UR {wg_ur(beta):+.4f}")
        print(f"  {'':24s} {'':10s}"
              + " ".join(f" {' ':1s}({se[i]:.4f})" for i in range(len(COLOURS))))


def colour_chain(fits: dict[str, dict], card: dict, reward_colour: Path) -> dict[str, list]:
    """How much of the corpus's colour order survives each step downstream: the
    games at both levels, then the reward's colours when d10 has run."""
    order = {"games (deck level)": fits[CHAIN_FIT]["beta"],
             "games (card level)": [card["mean_card_win_rate"][c] for c in COLOURS]}
    if reward_colour.exists():
        reward = read_json(reward_colour)["fits"][d10.REWARD_FIT]["beta"]
        order["reward"] = reward[:len(COLOURS)]
    return order


def print_colour_chain(order: dict[str, list]) -> None:
    print("\n=== colour order at each step of the chain ===")
    ref = order["games (deck level)"]
    for label, v in order.items():
        seq = " > ".join(colours_best_first(v))
        print(f"  {label:22s} {seq}    (rank corr with the games {spearman(v, ref):+.2f})")
    if "reward" in order:
        print("  " + order_agreement(colours_best_first(ref), colours_best_first(order["reward"])))


def run(args: argparse.Namespace) -> None:
    colours = ColourResolver(args.cards_path)
    rank = card_column(args.forge_hints, "draft_rank", -1.0)  # lower is picked earlier, so negate
    print(f"exogenous card grader: {len(rank)} names with a Forge draft rank")
    card = card_level(colours, args.winnability_labels)
    print_card_level(card)

    scan = GameScan(DeckGrader(colours, rank), args.stride, args.max_matches)
    scan.read(iter_matches(args.matches))
    print(f"\n{len(scan.rows)} games kept out of {scan.seen} scanned "
          f"({len(colours.unresolved)} card names unresolved)")
    design = GameDesign.of(scan.rows)
    fits = deck_level_fits(design)
    print_deck_level(design, fits)

    order = colour_chain(fits, card, args.reward_colour)
    print_colour_chain(order)
    ref = order["games (deck level)"]
    write_json(args.out_dir / OUTPUT,
               {"n_games": len(scan.rows), "n_scanned": scan.seen, "stride": args.stride,
                "a_win_rate": float(design.y.mean()), "fits": fits, "card_level": card,
                "chain": {"values": order,
                          "rho_with_games": {k: spearman(v, ref) for k, v in order.items()}}})
    print(f"\nwrote {args.out_dir / OUTPUT}")


if __name__ == "__main__":
    sys.exit(main())
