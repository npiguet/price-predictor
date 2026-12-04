"""Shared harness for scorer-behavior probes.

Loads the gen-4 production scorer once, provides batched deck scoring by raw
embedding matrix, a deduplicating bank of decks to score, memoized per-card
facts (types, mana cost, keywords, empirical winnability labels), and the readers
of the match, pool and generated-deck corpora the probes sample from.

All probe scripts import from this module. Every input and output path comes
from the command line (``add_scorer_arguments``, ``--out-dir``); nothing here
reads or writes a fixed location.
"""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from _domain.card import Card
from _lib import corpora
from scorer_probes.card_store import FC, is_basic, nonbasic

from price_predictor.domain.value_objects import WUBRG
from price_predictor.infrastructure.torch_checkpoint import exit_2_on_missing_entry
from sealed.domain import card_embedding_layout as layout
from sealed.infrastructure.converted_card_locator import ConvertedCardLocator
from sealed.infrastructure.match_outcome_reader import MatchOutcome, parse_match_outcome
from sealed.infrastructure.pool_file_reader import (
    GeneratedDeck,
    SealedPool,
    parse_generated_decks,
    parse_pools,
)
from sealed.infrastructure.scorer_store import ScorerStore

DATA_DIR = Path(__file__).resolve().parent


def add_scorer_arguments(
    parser: argparse.ArgumentParser, *, winnability_labels: bool = True
) -> None:
    """The scorer checkpoint and the converted cards (with their embeddings)
    every ``Probe`` loads, and the card winnability labels."""
    parser.add_argument("--scorer-checkpoint", type=Path, required=True,
                        help="The scorer checkpoint probed.")
    parser.add_argument("--cards-path", type=Path, required=True,
                        help="Converted cards with the embeddings the scorer reads.")
    if winnability_labels:
        parser.add_argument("--winnability-labels", type=Path, required=True,
                            help="winnability-labels.txt, the winnability labels.")


@dataclass(frozen=True)
class ContextCorpus:
    """A sealed pools file and the generated decks built from its pools."""

    pools: Path
    decks: Path

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> ContextCorpus:
        return cls(args.pools, args.decks)


def add_context_corpus_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pools", type=Path, required=True, help="The sealed pools file.")
    parser.add_argument("--decks", type=Path, required=True,
                        help="The generated decks built from those pools.")


def add_match_file_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--match-file", type=Path, required=True,
                        help="The Bo7 match-outcome file the probe's decks come from "
                             "(gen-5 against gen-4 and Forge).")


def add_match_files_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--match-files", type=Path, nargs="+", required=True,
                        help="The Bo7 self-play match-outcome files, oldest first.")


def land_mask(mat):
    """Per row of a stacked (..., d_model) embedding array or tensor, whether
    its deterministic block flags a land."""
    return mat[..., -FC + layout.IS_LAND] > 0.5


@dataclass(frozen=True)
class Preset:
    """A run-size knob's full-run value and the tiny value ``--smoke`` uses."""

    full: Any
    smoke: Any


def apply_presets(args, presets: dict[str, Preset]) -> None:
    """Fill every ``args.<name>`` left at None (or never declared) from its
    preset, picked by ``args.smoke``: an explicit flag always wins."""
    for name, preset in presets.items():
        if getattr(args, name, None) is None:
            setattr(args, name, preset.smoke if args.smoke else preset.full)


class Probe:
    """Production scorer + embedding locator, batched scoring."""

    def __init__(self, checkpoint: Path, cards_path: Path, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint = checkpoint
        with exit_2_on_missing_entry():
            self.model = ScorerStore().load_model(checkpoint, self.device)
        self.locator = ConvertedCardLocator(cards_path)
        self.d_model = self.model.config.d_model

    @classmethod
    def from_args(cls, args: argparse.Namespace, device: str | None = None) -> Probe:
        """The probe ``add_scorer_arguments``' flags name."""
        return cls(args.scorer_checkpoint, args.cards_path, device=device)

    def embedding(self, name: str) -> np.ndarray | None:
        """Embedding for a card name; None for basics/missing."""
        if is_basic(name):
            return None
        return self.locator.load_embedding(name)

    def deck_matrix(self, deck: list[str]) -> np.ndarray:
        """Stack the deck's non-basic embeddings; silently drops basics,
        raises if any non-basic card is missing (probes need exact inputs)."""
        rows = []
        for n in nonbasic(deck):
            e = self.embedding(n)
            if e is None:
                raise KeyError(f"no embedding for card: {n!r}")
            rows.append(e)
        return np.stack(rows).astype(np.float32)

    def deck_matrix_or_none(self, deck: Iterable[str]) -> np.ndarray | None:
        """``deck_matrix``, or None when a nonbasic card has no embedding."""
        try:
            return self.deck_matrix(list(deck))
        except KeyError:
            return None

    @torch.no_grad()
    def score_matrices(self, mats: list[np.ndarray], batch_size: int = 512,
                       on_batch: Callable | None = None) -> np.ndarray:
        """Score decks given as (n_cards, d_model) float32 matrices.

        ``on_batch(cards, mask)`` runs after each batch's forward pass with the
        padded inputs on the model's device, so a caller's forward hooks can
        align what they captured with the batch.
        """
        out = np.empty(len(mats), dtype=np.float64)
        for lo in range(0, len(mats), batch_size):
            chunk = mats[lo:lo + batch_size]
            mx = max(m.shape[0] for m in chunk)
            batch = torch.zeros(len(chunk), mx, self.d_model)
            mask = torch.zeros(len(chunk), mx, dtype=torch.bool)
            for i, m in enumerate(chunk):
                batch[i, : m.shape[0]] = torch.from_numpy(np.ascontiguousarray(m))
                mask[i, : m.shape[0]] = True
            batch, mask = batch.to(self.device), mask.to(self.device)
            s = self.model(batch, mask)
            out[lo:lo + len(chunk)] = s.squeeze(-1).float().cpu().numpy()
            if on_batch is not None:
                on_batch(batch, mask)
        return out

    def score_streaming(self, n: int, build: Callable[[int], np.ndarray],
                        batch_size: int = 1024, label: str = "") -> np.ndarray:
        """Score ``n`` decks whose matrices ``build(i)`` materializes one batch at a time.

        Stacking every matrix first would hold a whole corpus resident (gigabytes);
        building per batch is numerically identical and stays at a few MB.
        """
        out = np.empty(n, dtype=np.float64)
        for lo in range(0, n, batch_size):
            hi = min(n, lo + batch_size)
            out[lo:hi] = self.score_matrices([build(i) for i in range(lo, hi)],
                                             batch_size=batch_size)
            if label:
                print(f"  {label} scored {hi}/{n}", flush=True)
        return out


def deck_key(cards: Iterable[str]) -> tuple[str, ...]:
    """A deck's sorted nonbasic multiset: what the scorer sees of it, and what
    ``DeckBank`` scores it by."""
    return tuple(sorted(nonbasic(cards)))


def swapped(names: Sequence[str], repl: Mapping[int, str]) -> list[str]:
    """``names`` with the card at each index of ``repl`` replaced by its value."""
    out = list(names)
    for i, name in repl.items():
        out[i] = name
    return out


class Pool:
    """Swap-in candidates: pool card names, picked greedily by a swap key."""

    def __init__(self, book: CardBook, names: list[str]):
        self.book, self.names = book, names

    def pick(self, out_info: CardInfo, key, used: set[int] = frozenset()) -> int | None:
        """The index of the best unused candidate for ``out_info`` (the first on
        a tie), None when the key rejects them all."""
        found = [(k, j) for k, j in ((key(out_info, self.book.get(n)), j)
                                     for j, n in enumerate(self.names) if j not in used)
                 if k is not None]
        return min(found)[1] if found else None

    def pairs(self, deck: list[str], outs: list[int], kmax: int, key) -> list[tuple[int, str]]:
        """Greedily match swap-out slots to candidates. Out slots are consumed in
        the order given; one with no legal candidate is skipped (the next is
        tried) rather than ending the matching."""
        used: set[int] = set()
        pairs: list[tuple[int, str]] = []
        for i in outs:
            if len(pairs) >= kmax:
                break
            j = self.pick(self.book.get(deck[i]), key, used)
            if j is not None:
                used.add(j)
                pairs.append((i, self.names[j]))
        return pairs

    def count_mv(self, mv: float) -> int:
        return sum(1 for n in self.names if self.book.get(n).mv == mv)


class DeckBank:
    """Distinct decks, keyed by their sorted card multiset, each scored once.

    The scorer is permutation-invariant over the card set, so equal multisets
    collapse to one forward pass. ``embed(name)`` supplies a card's embedding,
    or None for a card no deck may hold; basics are dropped from every deck.
    """

    def __init__(self, embed: Callable[[str], np.ndarray | None]):
        self._embed = embed
        self.emb: dict[str, np.ndarray] = {}
        self.missing: set[str] = set()
        self.index: dict[tuple[str, ...], int] = {}
        self.keys: list[tuple[str, ...]] = []
        self.scores = np.empty(0, dtype=np.float64)

    def card_ok(self, name: str) -> bool:
        if name in self.emb:
            return True
        if name in self.missing:
            return False
        e = self._embed(name)
        if e is None:
            self.missing.add(name)
            return False
        self.emb[name] = np.asarray(e, dtype=np.float32)
        return True

    def add(self, deck: Iterable[str]) -> int | None:
        """The deck's index; None if it is empty or holds an unusable card."""
        key = deck_key(deck)
        if not key:
            return None
        hit = self.index.get(key)
        if hit is not None:
            return hit
        if not all(self.card_ok(c) for c in key):
            return None
        self.index[key] = len(self.keys)
        self.keys.append(key)
        return self.index[key]

    def matrix(self, i: int) -> np.ndarray:
        """A fresh (n_cards, d_model) float32 matrix for distinct deck ``i``."""
        return np.stack([self.emb[c] for c in self.keys[i]])

    def score_all(self, probe: Probe, which: list[int], batch: int = 1024,
                  transform: Callable[[np.ndarray, int], np.ndarray] | None = None
                  ) -> np.ndarray:
        """Score decks ``which``; ``transform(matrix, i)`` edits a deck's fresh
        matrix before it is scored."""
        def build(j: int) -> np.ndarray:
            mat = self.matrix(which[j])
            return mat if transform is None else transform(mat, which[j])

        return probe.score_streaming(len(which), build, batch)

    def score_pending(self, probe: Probe, batch: int = 1024, label: str = "") -> None:
        """Score every deck added since the last call."""
        start = len(self.scores)
        new = probe.score_streaming(len(self.keys) - start,
                                    lambda j: self.matrix(start + j), batch, label)
        self.scores = np.concatenate([self.scores, new])

    def score(self, i: int) -> float:
        return float(self.scores[i])


def decided_matches(path: Path, limit: int | None = None):
    """``(matches, undecided, malformed)`` over the head of a match-outcome file.

    ``matches`` holds ``(match, winner)`` for the first ``limit`` (all when falsy)
    matches one side won more games of; ``undecided`` counts drawn ones and
    ``malformed`` the lines that do not parse.
    """
    rows: list[tuple[MatchOutcome, str]] = []
    undecided = malformed = 0
    with corpora.open_text(path) as handle:
        for line in handle:
            try:
                match = parse_match_outcome(line)
            except ValueError:
                malformed += 1
                continue
            winner = corpora.decided_winner(match)
            if winner is None:
                undecided += 1
                continue
            rows.append((match, winner.value))
            if limit and len(rows) >= limit:
                break
    return rows, undecided, malformed


def method_pair(method_a: str, method_b: str) -> str:
    """The builder methods of a match, side-free: ``"a vs b"`` in sorted order."""
    return " vs ".join(sorted((method_a, method_b)))


@dataclass(frozen=True)
class BankedMatch:
    """A decided match with both decks in a ``DeckBank``: the winner's and the
    loser's deck index and the ``method_pair``."""

    win: int
    lose: int
    pair: str


def bank_matches(bank: DeckBank, rows) -> tuple[list[BankedMatch], int]:
    """``(matches, dropped)``: the ``decided_matches`` rows whose two decks
    ``bank`` accepts, in order, and the number it refused."""
    kept: list[BankedMatch] = []
    dropped = 0
    for m, winner in rows:
        ia, ib = bank.add(m.deck_a.cards), bank.add(m.deck_b.cards)
        if ia is None or ib is None:
            dropped += 1
            continue
        win, lose = (ia, ib) if winner == "A" else (ib, ia)
        kept.append(BankedMatch(win, lose, method_pair(m.method_a, m.method_b)))
    return kept, dropped


@dataclass(frozen=True)
class MatchIndex:
    """The distinct decks of some matches, in bank order, and each match's
    winner and loser as positions into them: score ``decks`` once, then
    ``margin`` reads every match."""

    decks: list[int]
    win: np.ndarray
    lose: np.ndarray

    @classmethod
    def of(cls, matches: Sequence[BankedMatch]) -> MatchIndex:
        decks = sorted({i for m in matches for i in (m.win, m.lose)})
        pos = {d: j for j, d in enumerate(decks)}
        return cls(decks, np.array([pos[m.win] for m in matches], dtype=np.int64),
                   np.array([pos[m.lose] for m in matches], dtype=np.int64))

    def __len__(self) -> int:
        """The number of matches."""
        return len(self.win)

    def margin(self, scores: np.ndarray) -> np.ndarray:
        """Per match, the winner's score minus the loser's, from the scores of ``decks``."""
        return scores[self.win] - scores[self.lose]


def per_pair_accuracy(correct: np.ndarray, pairs: list[str]) -> dict[str, dict]:
    """Per method pair, in sorted order, its match count and mean of ``correct``."""
    out = {}
    for pr in sorted(set(pairs)):
        ix = [i for i, p in enumerate(pairs) if p == pr]
        out[pr] = {"n": len(ix), "acc": float(correct[ix].mean())}
    return out


@dataclass(frozen=True)
class MatchDeck:
    """One side of a match line: the deck a builder method built for a set."""

    method: str
    set_code: str
    cards: tuple[str, ...]
    line: int  # 0-based line of its match file

    @property
    def key(self) -> tuple[str, ...]:
        """``deck_key`` of the deck."""
        return deck_key(self.cards)

    @classmethod
    def side_of(cls, match: MatchOutcome, side: str, line: int) -> MatchDeck:
        """Side ``"A"`` or ``"B"`` of a match on ``line``."""
        method, deck = (match.method_a, match.deck_a) if side == "A" else (match.method_b,
                                                                            match.deck_b)
        return cls(method, match.set_code, tuple(deck.cards), line)


def match_decks(files: Iterable[Path], sides: str = "AB",
                lines: int | None = None) -> Iterator[MatchDeck]:
    """Every deck of the match files, in file order: ``sides`` picks the match
    sides read, ``lines`` the head of each file read (all when falsy). A
    missing file is reported and skipped."""
    for path in files:
        if not path.exists():
            print("missing:", path, flush=True)
            continue
        for line, m in enumerate(islice(corpora.iter_matches(path), lines or None)):
            yield from (MatchDeck.side_of(m, side, line) for side in sides)


def by_method(deck: MatchDeck) -> Hashable:
    return deck.method


@dataclass(frozen=True)
class DeckQuota:
    """At most ``cap`` decks per group. ``group(deck)`` names the group a deck
    counts towards, or None to skip it; ``cap`` is one number for every group,
    a ``cap(group)`` callable, or None for no cap."""

    cap: int | Callable[[Hashable], int] | None = None
    group: Callable[[MatchDeck], Hashable | None] = by_method

    def limit(self, group: Hashable) -> float:
        if self.cap is None:
            return math.inf
        return self.cap(group) if callable(self.cap) else self.cap

    def has_room(self, group: Hashable | None, taken: Counter) -> bool:
        """Whether a deck of ``group`` may still be taken."""
        return group is not None and taken[group] < self.limit(group)


def sample_match_decks(decks: Iterable[MatchDeck], quota: DeckQuota = DeckQuota(),
                       make: Callable[[MatchDeck], Any] | None = None) -> Iterator:
    """The distinct ``decks`` (``match_decks``), in order, within ``quota``.

    Two decks are the same when their ``MatchDeck.key`` is: the scorer never
    sees basics, so builds differing only in their basics count once.
    ``make(deck)`` turns a deck into what is yielded, or None to reject it: a
    rejected deck counts towards no cap and is not offered again.
    """
    seen: set[tuple[str, ...]] = set()
    taken: Counter = Counter()
    for d in decks:
        g = quota.group(d)
        if not quota.has_room(g, taken) or d.key in seen:
            continue
        seen.add(d.key)
        out = d if make is None else make(d)
        if out is None:
            continue
        taken[g] += 1
        yield out


class ColourSource(Enum):
    """Where ``CardInfo.colors`` reads a card's colours from."""

    FLAGS = "flags"   # the colour flags (devoid cards are colourless)
    PIPS = "pips"     # the colours that carry a cost pip


def _flagged(slots, threshold: float) -> frozenset[str]:
    return frozenset(c for c, f in zip(WUBRG, slots) if float(f) > threshold)


@dataclass(frozen=True)
class DetBlock:
    """The deterministic features that trail a card embedding, by name."""

    values: np.ndarray

    @classmethod
    def of(cls, emb: np.ndarray) -> DetBlock:
        return cls(emb[-FC:])

    @property
    def is_land(self) -> bool:
        return float(self.values[layout.IS_LAND]) > 0.5

    @property
    def mana_value(self) -> float:
        return float(self.values[layout.MANA_VALUE])

    @property
    def pips(self) -> np.ndarray:
        """The W, U, B, R, G pip counts."""
        return np.asarray(self.values[layout.COLOR_PIPS], dtype=np.float64)

    @property
    def generic(self) -> float:
        return float(self.values[layout.GENERIC])

    @property
    def power(self) -> float:
        return float(self.values[layout.POWER])

    @property
    def toughness(self) -> float:
        return float(self.values[layout.TOUGHNESS])

    @property
    def n_colours(self) -> int:
        """How many colour flags are set."""
        return int(sum(self.values[layout.COLOR_FLAGS]))

    @property
    def produces_any(self) -> bool:
        """Whether the card produces mana of any colour, or colourless."""
        v = self.values
        return float(v[layout.PRODUCES_COLORS].sum() + v[layout.PRODUCES_COLORLESS]) > 0

    def colours(self, source: ColourSource) -> frozenset[str]:
        if source is ColourSource.PIPS:
            return _flagged(self.values[layout.COLOR_PIPS], 0.0)
        return _flagged(self.values[layout.COLOR_FLAGS], 0.5)

    @property
    def produces(self) -> frozenset[str]:
        """The colours of mana the card produces."""
        return _flagged(self.values[layout.PRODUCES_COLORS], 0.5)


@dataclass(frozen=True, eq=False)
class CardInfo:
    """One card as the scorer probes read it: its ``Card``, its embedding,
    the facts its deterministic block holds and its winnability label.

    ``q`` is the card's ``shrunk_play_score`` label (None when blank); ``qv``
    is the label or the book's fallback where it is blank, None when the book
    has no fallback.
    """

    name: str
    card: Card
    emb: np.ndarray
    is_land: bool          # the deterministic block's land flag
    mv: float
    pips: np.ndarray
    colors: frozenset[str]
    produces: frozenset[str]
    # '/' in the mana cost line == hybrid or phyrexian; those contaminate pip
    # counting, so every probe excludes them as swap candidates.
    hybrid: bool
    # split / adventure / transform / meld: the converted text marks the second
    # face with a bare 'ALTERNATE' line ('alternate cost:' is a different thing --
    # madness and friends -- and must not match).
    is_multiface: bool
    q: float | None
    qv: float | None = None

    @property
    def is_creature(self) -> bool:
        return self.card.is_creature

    @property
    def is_removal(self) -> bool:
        """``Card.is_removal``: creatures with removal text included."""
        return self.card.is_removal


def median_label(winnability_labels: dict) -> float:
    """The median ``shrunk_play_score`` over the labelled cards, 0 when none is."""
    vals = [r["shrunk_play_score"] for r in winnability_labels.values()
            if r.get("shrunk_play_score") is not None]
    return float(np.median(vals)) if vals else 0.0


class CardBook:
    """Memoized per-name ``CardInfo``.

    ``get`` returns None for an unusable card (basic land, missing ``.npz`` or
    missing ``.txt``). With a ``q_fallback`` (a number, or ``"median"`` for
    ``median_label``) each entry carries ``qv``, for the probes that order
    cards by label. ``colors`` reads ``colors_from``.
    """

    def __init__(self, probe: Probe, winnability_labels: dict, q_fallback=None,
                 colors_from: ColourSource = ColourSource.FLAGS):
        self.probe = probe
        self.wr = winnability_labels
        if q_fallback == "median":
            q_fallback = median_label(winnability_labels)
        self.q_fallback = q_fallback
        self.colors_from = colors_from
        self._cache: dict[str, CardInfo | None] = {}

    @classmethod
    def from_args(cls, probe: Probe, args: argparse.Namespace, **kwargs) -> CardBook:
        """The book over ``--winnability-labels``' labels."""
        return cls(probe, corpora.load_winnability_labels(args.winnability_labels), **kwargs)

    def get(self, name: str) -> CardInfo | None:
        if name not in self._cache:
            self._cache[name] = self._build(name)
        return self._cache[name]

    def _card(self, name: str) -> Card | None:
        """The card with its embedding; None for a basic or a missing file."""
        if is_basic(name):
            return None
        emb = self.probe.embedding(name)
        text = None if emb is None else self.probe.locator.load_text(name)
        return None if text is None else Card(text, emb)

    def _label(self, name: str) -> tuple[float | None, float | None]:
        """``(q, qv)``."""
        q = (self.wr.get(name) or {}).get("shrunk_play_score")
        if self.q_fallback is None:
            return q, None
        return q, self.q_fallback if q is None else float(q)

    def _build(self, name: str) -> CardInfo | None:
        card = self._card(name)
        if card is None:
            return None
        det = DetBlock.of(card.embedding)
        q, qv = self._label(name)
        return CardInfo(
            name=name, card=card,
            emb=np.ascontiguousarray(card.embedding, dtype=np.float32),
            is_land=det.is_land, mv=det.mana_value, pips=det.pips,
            colors=det.colours(self.colors_from), produces=det.produces,
            hybrid="/" in (card.cost_text or ""),
            is_multiface=" // " in name or card.has_second_face,
            q=q, qv=qv,
        )


def deck_pips(book: CardBook, deck: list[str]) -> np.ndarray:
    pips = np.zeros(5)
    for n in deck:
        info = book.get(n)
        if info is not None:
            pips += info.pips
    return pips


def main_colors(book: CardBook, deck: list[str], k: int = 2) -> tuple[str, ...]:
    """The deck's top-k pip colors (only colors actually present)."""
    pips = deck_pips(book, deck)
    order = np.argsort(-pips)
    return tuple(WUBRG[i] for i in order[:k] if pips[i] > 0)


def lines_by_set(pools: list[SealedPool], decks: list[GeneratedDeck]) -> dict[str, list[int]]:
    """The indices of the lines whose pool and deck share a set, by set."""
    by_set: dict[str, list[int]] = {}
    for i, (pool, deck) in enumerate(zip(pools, decks)):
        if pool.set_code == deck.set_code:
            by_set.setdefault(pool.set_code, []).append(i)
    return by_set


def round_robin(by_set: dict[str, list[int]], rng: random.Random) -> list[int]:
    """Each set's lines shuffled, then dealt one per set in a shuffled set order."""
    for v in by_set.values():
        rng.shuffle(v)
    set_order = sorted(by_set)
    rng.shuffle(set_order)
    depth = max((len(v) for v in by_set.values()), default=0)
    return [by_set[s][d] for d in range(depth) for s in set_order if d < len(by_set[s])]


def context_queue(pools_path: Path, decks_path: Path, rng: random.Random):
    """``(pools, decks, queue)``: the line-aligned pool and deck corpora, and the
    indices of their same-set lines in a seeded round-robin over sets, so a
    sample drawn from the head of the queue spreads over sets instead of
    clumping in one."""
    pools = parse_pools(pools_path)
    decks = parse_generated_decks(decks_path)
    if len(pools) != len(decks):
        raise SystemExit(f"corpus misalignment: {len(pools)} pools vs {len(decks)} decks")
    return pools, decks, round_robin(lines_by_set(pools, decks), rng)


@dataclass(frozen=True)
class Context:
    """A (pool, deck) line of the corpus: the deck's nonbasic cards, the pool
    cards it left (with multiplicity), its top-two pip colours and how many
    colours carry a pip."""

    cid: int
    set_code: str
    deck: list[str]
    avail: Counter
    main: tuple[str, ...]
    n_colors: int


def resolve_context(book: CardBook, pools, decks, idx: int) -> Context | None:
    """The context at line ``idx``; None unless every card resolves and the
    pool holds a card the deck did not take."""
    pool = pools[idx].cards
    deck = nonbasic(decks[idx].cards)
    if not all(book.get(n) is not None for n in [*pool, *deck]):
        return None
    avail = Counter(pool) - Counter(deck)
    if not avail:
        return None
    return Context(cid=idx, set_code=pools[idx].set_code, deck=deck, avail=avail,
                   main=main_colors(book, deck), n_colors=int((deck_pips(book, deck) > 0).sum()))


class ContextStream:
    """The resolvable contexts of a pool and deck corpus, in ``context_queue``
    order; ``skipped`` counts the unresolvable lines passed so far."""

    def __init__(self, book: CardBook, corpus: ContextCorpus, rng: random.Random):
        self.book = book
        self.pools, self.decks, self.queue = context_queue(corpus.pools, corpus.decks, rng)
        self.skipped = 0

    def __iter__(self) -> Iterator[Context]:
        for idx in self.queue:
            ctx = resolve_context(self.book, self.pools, self.decks, idx)
            if ctx is None:
                self.skipped += 1
            else:
                yield ctx
