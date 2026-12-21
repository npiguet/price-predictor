"""P0.4 -- streaming label-side aggregation over the per-game cards-played corpus.

One pass over ~974k game lines of
``cards-played-bo1-embedding.cleaned.txt`` producing, per card:

* the four primary counters (wins/losses x played/in-deck) and their
  played-first (owner was the starter) slices -- exactly the spec pseudocode
  in ``specs/2026-05-03-card-winnability-pretraining.md``;
* the mediation triple  w = P(win | in deck),  a = P(played | win),
  b = P(played | loss),  m = (a+b)/2,  d = a - b, with the exact identity
  ``score_overall = m*(2w-1) + d/2``;
* matchup-stratified counters (forge-best vs forge-best; any forge
  method vs the same forge method);
* game-length-stratified counters, bucketing each game by the OWNING
  side's ``len(cards_played)``;
* an odd/even split-half assignment (per card, alternating over that
  card's own in-deck appearances) for a reliability floor.

Also accumulates per-set aggregates (mean raw score contribution, gold and
pip density of the decks seen) and per-build-method win rates.

Reads the corpus through ``sealed``'s ``corpus_files``: a malformed
line stops the run, and an unterminated last line (a crash mid-write) is
dropped.

CPU only.  Outputs ``l_mediation_table.pkl`` in ``--out-dir``.
"""

from __future__ import annotations

import argparse
import bisect
import pickle
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib.probe_run import add_out_dir_argument, run_probe  # noqa: E402
from mediation_table import (  # noqa: E402
    ALL_GAMES,
    LEN_BUCKET_LABELS,
    PLAY_GAMES,
    TOT_BUCKET_LABELS,
    Stratum,
    draw_score,
    stratum_scores,
)

from sealed.domain.match import CardsPlayedRow
from sealed.infrastructure.corpus_files import iter_cards_played  # noqa: E402

OUT_NAME = "l_mediation_table.pkl"

N_LEN_BUCKETS = len(LEN_BUCKET_LABELS)
# The lowest count of every bucket after the first, for one side and for both.
LEN_BUCKET_STARTS = [5, 7, 9, 12]
TOT_BUCKET_STARTS = [11, 14, 17, 21]
# Room for the corpus names the card table lacks.
EXTRA_CARD_IDS = 20000
PROGRESS_EVERY = 100000

WIN, LOSS = 0, 1
IN_DECK, PLAYED = 0, 1
# Strata: all games; games the side started; the forge-best mirror; any forge
# method against itself; a game-length bucket by the owning side's (GL), the
# opponent's (OG) and both sides' (TG) distinct cards played; split half H,
# and split half restricted to games the side started (HP).
ALL, PLAY, FB, FF = 0, 1, 2, 3
GL = 4
OG = GL + N_LEN_BUCKETS
TG = OG + N_LEN_BUCKETS
H = TG + N_LEN_BUCKETS
HP = H + 2
N_STRATA = HP + 2


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, required=True,
                    help="cards-played-bo1-embedding.cleaned.txt, the per-game "
                         "cards-played corpus.")
    ap.add_argument("--card-table", type=Path, required=True,
                    help="card_table.pkl, the per-card feature table (p0b_card_table.py).")
    ap.add_argument("--limit", type=int, default=0, help="stop after N games (debug)")
    add_out_dir_argument(ap)
    ap.add_argument("--out", type=Path, default=None,
                    help=f"output path (default: {OUT_NAME} in --out-dir)")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


class CardIds:
    """Card name -> counter index: the card table's rows first, then each
    corpus name the table lacks, in the order the corpus first names it."""

    def __init__(self, table_names: list[str]) -> None:
        self.table_names = table_names
        self.index: dict[str, int] = {n: i for i, n in enumerate(table_names)}
        self.extra: list[str] = []
        self.capacity = len(table_names) + EXTRA_CARD_IDS

    def ids(self, cards: list[str]) -> list[int]:
        try:
            return [self.index[c] for c in cards]
        except KeyError:
            return [self._id(c) for c in cards]

    def _id(self, card: str) -> int:
        j = self.index.get(card)
        if j is None:
            j = len(self.index)
            if j >= self.capacity:
                raise RuntimeError("card id capacity exceeded")
            self.index[card] = j
            self.extra.append(card)
        return j

    @property
    def names(self) -> list[str]:
        return self.table_names + self.extra


@dataclass(frozen=True)
class Game:
    """One game as card ids: the winning and the losing side's played cards
    (``*_played``) and whole decks (``*_deck``, played first)."""

    row: CardsPlayedRow
    won_played: np.ndarray
    won_deck: np.ndarray
    lost_played: np.ndarray
    lost_deck: np.ndarray

    @classmethod
    def of(cls, row: CardsPlayedRow, ids: CardIds) -> Game:
        if row.winner.value == "A":
            wp, wn = row.cards_played_a, row.cards_not_played_a
            lp, ln = row.cards_played_b, row.cards_not_played_b
        else:
            wp, wn = row.cards_played_b, row.cards_not_played_b
            lp, ln = row.cards_played_a, row.cards_not_played_a
        iwp, iwn, ilp, iln = ids.ids(wp), ids.ids(wn), ids.ids(lp), ids.ids(ln)
        return cls(row, np.array(iwp, dtype=np.int64), np.array(iwp + iwn, dtype=np.int64),
                   np.array(ilp, dtype=np.int64), np.array(ilp + iln, dtype=np.int64))

    @property
    def starter_won(self) -> bool:
        return self.row.winner == self.row.starter

    def side(self, outcome: int) -> tuple[np.ndarray, np.ndarray]:
        """``(deck, played)`` of the side with this outcome."""
        if outcome == WIN:
            return self.won_deck, self.won_played
        return self.lost_deck, self.lost_played


class StrataCounters:
    """One counter array, [stratum, outcome, kind, card]. A game adds 1 to the
    in-deck (and played) counters of every card on the winning side under
    WIN, and of every card on the losing side under LOSS, in each stratum
    the game belongs to for that side."""

    def __init__(self, capacity: int) -> None:
        self.C = np.zeros((N_STRATA, 2, 2, capacity), dtype=np.int64)
        self.appear = np.zeros(capacity, dtype=np.int64)

    def add(self, game: Game) -> None:
        self._tally(game, WIN, ALL)
        self._tally(game, LOSS, ALL)
        self._tally(game, WIN if game.starter_won else LOSS, PLAY)
        self._add_matchup(game)
        self._add_lengths(game)
        self._add_halves(game)

    def _tally(self, game: Game, outcome: int, s_deck, s_played=None) -> None:
        deck, played = game.side(outcome)
        self.C[s_deck, outcome, IN_DECK, deck] += 1
        self.C[s_deck if s_played is None else s_played, outcome, PLAYED, played] += 1

    def _add_matchup(self, game: Game) -> None:
        mA, mB = game.row.method_a, game.row.method_b
        if mA != mB or not mA.startswith("forge"):
            return
        # forge-best vs forge-best also belongs to the wider same-method stratum
        for st in ((FB, FF) if mA == "forge-best" else (FF,)):
            self._tally(game, WIN, st)
            self._tally(game, LOSS, st)

    def _add_lengths(self, game: Game) -> None:
        """Game-length strata: the owning side's played count (gl), the
        opponent's (og) and both sides' together (tg)."""
        n_won, n_lost = len(game.won_played), len(game.lost_played)
        bw = bisect.bisect_right(LEN_BUCKET_STARTS, n_won)
        bl = bisect.bisect_right(LEN_BUCKET_STARTS, n_lost)
        bt = bisect.bisect_right(TOT_BUCKET_STARTS, n_won + n_lost)
        self._tally(game, WIN, GL + bw)
        self._tally(game, LOSS, GL + bl)
        self._tally(game, WIN, OG + bl)
        self._tally(game, LOSS, OG + bw)
        self._tally(game, WIN, TG + bt)
        self._tally(game, LOSS, TG + bt)

    def _add_halves(self, game: Game) -> None:
        """Split halves: parity of each card's own in-deck appearance counter."""
        hw = self.appear[game.won_deck] & 1
        self.appear[game.won_deck] += 1
        hl = self.appear[game.lost_deck] & 1
        self.appear[game.lost_deck] += 1
        hw_played, hl_played = hw[: len(game.won_played)], hl[: len(game.lost_played)]
        self._tally(game, WIN, H + hw, H + hw_played)
        self._tally(game, LOSS, H + hl, H + hl_played)
        if game.starter_won:
            self._tally(game, WIN, HP + hw, HP + hw_played)
        else:
            self._tally(game, LOSS, HP + hl, HP + hl_played)

    def counts(self, s: int, stratum: Stratum, n_cards: int) -> dict:
        """Stratum ``s``'s four counter columns over the first ``n_cards`` ids."""
        n = slice(0, n_cards)
        return {stratum.column(outcome, kind): self.C[s, o, k, n]
                for outcome, o in (("wins", WIN), ("losses", LOSS))
                for kind, k in (("played", PLAYED), ("in_deck", IN_DECK))}


@dataclass
class CorpusTotals:
    """The corpus-level sums: per game, per set and per build method."""

    gold: np.ndarray
    pips: np.ndarray
    n_games: int = 0
    sum_played_w: int = 0
    sum_played_l: int = 0
    set_num: Counter = field(default_factory=Counter)  # Σ (played & win) − (played & loss)
    set_den: Counter = field(default_factory=Counter)  # in-deck observations
    set_games: Counter = field(default_factory=Counter)
    set_gold: Counter = field(default_factory=Counter)  # gold flags over in-deck observations
    set_pips: Counter = field(default_factory=Counter)  # pips over in-deck observations
    meth_w: Counter = field(default_factory=Counter)
    meth_l: Counter = field(default_factory=Counter)
    pair_ct: Counter = field(default_factory=Counter)

    def add(self, game: Game) -> None:
        self._add_set(game)
        row = game.row
        mA, mB = row.method_a, row.method_b
        winner, loser = (mA, mB) if row.winner.value == "A" else (mB, mA)
        self.meth_w[winner] += 1
        self.meth_l[loser] += 1
        self.pair_ct[(mA, mB)] += 1

    def _add_set(self, game: Game) -> None:
        sc = game.row.set_code
        n_won, n_lost = len(game.won_played), len(game.lost_played)
        won, lost = game.won_deck, game.lost_deck
        self.n_games += 1
        self.sum_played_w += n_won
        self.sum_played_l += n_lost
        self.set_num[sc] += n_won - n_lost
        self.set_den[sc] += len(won) + len(lost)
        self.set_games[sc] += 1
        self.set_gold[sc] += float(self.gold[won].sum() + self.gold[lost].sum())
        self.set_pips[sc] += float(self.pips[won].sum() + self.pips[lost].sum())

    def meta(self) -> dict:
        """The table's ``meta`` entries these totals fill, in the table's order."""
        return {
            "n_games": self.n_games,
            "sum_played_winner": self.sum_played_w,
            "sum_played_loser": self.sum_played_l,
            "set_num": dict(self.set_num),
            "set_den": dict(self.set_den),
            "set_games": dict(self.set_games),
            "set_gold": dict(self.set_gold),
            "set_pips": dict(self.set_pips),
            "method_wins": dict(self.meth_w),
            "method_losses": dict(self.meth_l),
            "pair_counts": {f"{a}|{b}": c for (a, b), c in self.pair_ct.items()},
        }


@dataclass(frozen=True)
class Aggregate:
    """What one pass over the corpus accumulates."""

    ids: CardIds
    counters: StrataCounters
    totals: CorpusTotals


def card_features(tbl: pd.DataFrame, capacity: int) -> tuple[np.ndarray, np.ndarray]:
    """``(gold, pips)`` per card id, for the per-set density sums: 0 past the
    table and for a row without converted text (no colours, no pips)."""
    n = len(tbl)
    pips = np.zeros(capacity, dtype=np.float64)
    gold = np.zeros(capacity, dtype=np.float64)
    pips[:n] = tbl["pips_total"].fillna(0.0).to_numpy(dtype=np.float64)
    gold[:n] = (tbl["n_colors"].to_numpy(dtype=np.float64) >= 2).astype(float)
    return gold, pips


def aggregate(args: argparse.Namespace, tbl: pd.DataFrame, t0: float) -> Aggregate:
    """One pass over the corpus (its first ``--limit`` games when given)."""
    ids = CardIds(list(tbl["card_name"]))
    gold, pips = card_features(tbl, ids.capacity)
    agg = Aggregate(ids, StrataCounters(ids.capacity), CorpusTotals(gold, pips))
    rows = iter_cards_played(args.corpus)
    for lineno, row in enumerate(islice(rows, args.limit) if args.limit else rows):
        game = Game.of(row, ids)
        agg.counters.add(game)
        agg.totals.add(game)
        if lineno % PROGRESS_EVERY == 0 and lineno:
            print(f"  {lineno:,} lines  {time.time() - t0:.0f}s", flush=True)
    return agg


def counter_frame(agg: Aggregate) -> pd.DataFrame:
    """One row per card id: its name and every stratum's four counters."""
    n_cards = len(agg.ids.index)

    def counts(s: int, stratum: Stratum) -> dict:
        return agg.counters.counts(s, stratum, n_cards)

    cols = {"card_name": agg.ids.names, **counts(ALL, ALL_GAMES),
            **counts(PLAY, PLAY_GAMES), **counts(FB, Stratum("fb_")), **counts(FF, Stratum("ff_"))}
    for b in range(N_LEN_BUCKETS):
        cols |= (counts(GL + b, Stratum(f"gl{b}_")) | counts(OG + b, Stratum(f"og{b}_"))
                 | counts(TG + b, Stratum(f"tg{b}_")))
    for h in (0, 1):
        cols |= counts(H + h, Stratum(f"h{h}_")) | counts(HP + h, Stratum(f"h{h}_", "_play"))
    return pd.DataFrame(cols)


def add_mediation_columns(df: pd.DataFrame) -> None:
    """The derived mediation quantities, from the counters."""
    n_in, score_overall, played_rate = stratum_scores(df, ALL_GAMES)
    n_play, play_score, _ = stratum_scores(df, PLAY_GAMES)
    df["n_in_deck"] = n_in
    df["n_played"] = df.wins_when_played + df.losses_when_played
    with np.errstate(divide="ignore", invalid="ignore"):
        df["w"] = df.wins_when_in_deck / n_in
        df["a"] = df.wins_when_played / df.wins_when_in_deck
        df["b"] = df.losses_when_played / df.losses_when_in_deck
        df["m"] = (df.a + df.b) / 2.0
        df["d"] = df.a - df.b
        df["played_rate"] = played_rate
        df["score_overall"] = score_overall
        df["n_in_deck_play"] = n_play
        df["play_score"] = play_score
        df["n_in_deck_draw"] = n_in - n_play
        df["draw_score"] = draw_score(df, ALL_GAMES)
        pp = df.wins_when_played / df.n_played
        pd_ = (df.wins_when_in_deck - df.wins_when_played) / (n_in - df.n_played)
        df["p_play"] = pp
        df["p_dead"] = pd_
        df["cast_lift"] = pp - pd_


def unknown_names(agg: Aggregate) -> dict[str, int]:
    """In-deck appearances of each name the card table lacks."""
    first = len(agg.ids.table_names)
    return {c: int(agg.counters.C[ALL, :, IN_DECK, first + i].sum())
            for i, c in enumerate(agg.ids.extra)}


def run(args: argparse.Namespace) -> None:
    out = args.out or args.out_dir / OUT_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    tbl = pickle.loads(args.card_table.read_bytes())

    t0 = time.time()
    agg = aggregate(args, tbl, t0)
    totals = agg.totals
    unknown = unknown_names(agg)
    print(f"read {totals.n_games:,} games, "
          f"{len(agg.ids.index):,} card ids ({len(agg.ids.extra)} new), "
          f"{time.time() - t0:.0f}s", flush=True)

    df = counter_frame(agg)
    add_mediation_columns(df)
    meta = {**totals.meta(), "unknown_names": unknown,
            "len_bucket_labels": LEN_BUCKET_LABELS, "tot_bucket_labels": TOT_BUCKET_LABELS,
            "corpus": str(args.corpus)}
    with open(out, "wb") as f:
        pickle.dump({"cards": df, "meta": meta}, f)
    print(f"wrote {out}  ({len(df):,} cards)")
    print(f"winner mean cards played {totals.sum_played_w / totals.n_games:.3f}  "
          f"loser {totals.sum_played_l / totals.n_games:.3f}")


if __name__ == "__main__":
    sys.exit(main())
