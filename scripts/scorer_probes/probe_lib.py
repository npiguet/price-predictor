"""Shared harness for scorer-behavior probes.

Loads the gen-4 production scorer once, provides batched deck scoring by raw
embedding matrix, a deduplicating bank of decks to score, memoized per-card
facts (types, mana cost, keywords, empirical win-rate labels), and the readers
of the match, pool and generated-deck corpora the probes sample from.

All probe scripts import from this module. Every input and output path comes
from the command line (``add_scorer_arguments``, ``--out-dir``); nothing here
reads or writes a fixed location.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from _domain.card import Card
from _lib import corpora

from price_predictor.domain.value_objects import WUBRG
from sealed.domain import card_embedding_layout as layout
from sealed.infrastructure.converted_card_locator import (
    BASIC_LAND_NAMES,
    ConvertedCardLocator,
)
from sealed.infrastructure.match_data_loader import MatchOutcome, parse_match_outcome
from sealed.infrastructure.pool_file_reader import parse_generated_decks, parse_pools
from sealed.infrastructure.scorer_store import ScorerStore

DATA_DIR = Path(__file__).resolve().parent

FC = layout.FEATURE_COUNT


def add_scorer_arguments(parser: argparse.ArgumentParser, *, win_rates: bool = True) -> None:
    """The scorer checkpoint and the converted cards (with their embeddings)
    every ``Probe`` loads, and the card win-rate labels."""
    parser.add_argument("--scorer-checkpoint", type=Path, required=True,
                        help="The scorer checkpoint probed.")
    parser.add_argument("--cards-path", type=Path, required=True,
                        help="Converted cards with the embeddings the scorer reads.")
    if win_rates:
        parser.add_argument("--win-rates", type=Path, required=True,
                            help="cards-win-rates.txt, the per-card win-rate labels.")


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


def is_basic(name: str) -> bool:
    return name.lower() in BASIC_LAND_NAMES


def nonbasic(deck: Iterable[str]) -> list[str]:
    return [c for c in deck if not is_basic(c)]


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


def score_streaming(probe: Probe, n: int, build: Callable[[int], np.ndarray],
                    batch_size: int = 1024, label: str = "") -> np.ndarray:
    """Score ``n`` decks whose matrices ``build(i)`` materializes one batch at a time.

    Stacking every matrix first would hold a whole corpus resident (gigabytes);
    building per batch is numerically identical and stays at a few MB.
    """
    out = np.empty(n, dtype=np.float64)
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        out[lo:hi] = probe.score_matrices([build(i) for i in range(lo, hi)],
                                          batch_size=batch_size)
        if label:
            print(f"  {label} scored {hi}/{n}", flush=True)
    return out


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
        key = tuple(sorted(nonbasic(deck)))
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
                  transform: Callable[[np.ndarray, int], np.ndarray] | None = None,
                  label: str = "") -> np.ndarray:
        """Score decks ``which``; ``transform(matrix, i)`` edits a deck's fresh
        matrix before it is scored."""
        def build(j: int) -> np.ndarray:
            mat = self.matrix(which[j])
            return mat if transform is None else transform(mat, which[j])

        return score_streaming(probe, len(which), build, batch, label)

    def score_pending(self, probe: Probe, batch: int = 1024, label: str = "") -> None:
        """Score every deck added since the last call."""
        done = len(self.scores)
        new = self.score_all(probe, list(range(done, len(self.keys))), batch, label=label)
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


@dataclass(frozen=True)
class MatchDeck:
    """One side of a match line: the deck a builder method built for a set."""

    method: str
    set_code: str
    cards: tuple[str, ...]
    line: int  # 0-based line of its match file

    @property
    def key(self) -> tuple[str, ...]:
        """The sorted nonbasic multiset: what ``DeckBank`` scores the deck by."""
        return tuple(sorted(nonbasic(self.cards)))


def sample_match_decks(files: Iterable[Path], cap: int | Callable[[Hashable], int] | None = None,
                       *, group: Callable[[MatchDeck], Hashable | None] = lambda d: d.method,
                       make: Callable[[MatchDeck], Any] | None = None, sides: str = "AB",
                       lines: int | None = None) -> Iterator:
    """The distinct decks of match files, in file order, at most ``cap`` per group.

    Two decks are the same when their ``MatchDeck.key`` is: the scorer never
    sees basics, so builds differing only in their basics count once.
    ``group(deck)`` names the cap a deck counts towards, or None to skip it;
    ``cap`` is one number for every group or a ``cap(group)`` callable.
    ``make(deck)`` turns a deck into what is yielded, or None to reject it: a
    rejected deck counts towards no cap and is not offered again. ``sides``
    picks the match sides read, ``lines`` the head of each file read (all
    when falsy). A missing file is reported and skipped.
    """
    seen: set[tuple[str, ...]] = set()
    taken: Counter = Counter()
    for path in files:
        if not path.exists():
            print("missing:", path, flush=True)
            continue
        for line, m in enumerate(islice(corpora.iter_matches(path), lines or None)):
            for side in sides:
                method, deck = (m.method_a, m.deck_a) if side == "A" else (m.method_b, m.deck_b)
                d = MatchDeck(method, m.set_code, tuple(deck.cards), line)
                g = group(d)
                if g is None or (cap is not None
                                 and taken[g] >= (cap(g) if callable(cap) else cap)):
                    continue
                if d.key in seen:
                    continue
                seen.add(d.key)
                out = d if make is None else make(d)
                if out is None:
                    continue
                taken[g] += 1
                yield out


def load_win_rates(path: Path) -> dict[str, dict]:
    """cards-win-rates.txt -> name -> label dict (None for empty cells)."""
    return corpora.load_win_rates(path)


def det_features(emb: np.ndarray) -> dict:
    """Named deterministic features from the trailing block of an embedding."""
    d = emb[-FC:]
    pips = d[layout.COLOR_PIPS]
    return {
        "is_land": d[layout.IS_LAND],
        "pips_w": pips[0], "pips_u": pips[1], "pips_b": pips[2], "pips_r": pips[3],
        "pips_g": pips[4],
        "generic": d[layout.GENERIC],
        "mv": d[layout.MANA_VALUE],
        "colors": int(sum(d[layout.COLOR_FLAGS])),
        "power": d[layout.POWER],
        "toughness": d[layout.TOUGHNESS],
        "produces_any": float(d[layout.PRODUCES_COLORS].sum() + d[layout.PRODUCES_COLORLESS]) > 0,
    }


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
    the facts its deterministic block holds and its win-rate label.

    ``q`` is the card's ``shrunk_score_play`` label (None when blank); ``qv``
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


def median_label(win_rates: dict) -> float:
    """The median ``shrunk_score_play`` over the labelled cards, 0 when none is."""
    vals = [r["shrunk_score_play"] for r in win_rates.values()
            if r.get("shrunk_score_play") is not None]
    return float(np.median(vals)) if vals else 0.0


class CardBook:
    """Memoized per-name ``CardInfo``.

    ``get`` returns None for an unusable card (basic land, missing ``.npz`` or
    missing ``.txt``). With a ``q_fallback`` (a number, or ``"median"`` for
    ``median_label``) each entry carries ``qv``, for the probes that order
    cards by label. ``colors`` reads ``colors_from``.
    """

    def __init__(self, probe: Probe, win_rates: dict, q_fallback=None,
                 colors_from: ColourSource = ColourSource.FLAGS):
        self.probe = probe
        self.wr = win_rates
        if q_fallback == "median":
            q_fallback = median_label(win_rates)
        self.q_fallback = q_fallback
        self.colors_from = colors_from
        self._cache: dict[str, CardInfo | None] = {}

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
        q = (self.wr.get(name) or {}).get("shrunk_score_play")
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


def context_queue(pools_path: Path, decks_path: Path, rng: random.Random):
    """``(pools, decks, queue)``: the line-aligned pool and deck corpora, and the
    indices of their same-set lines in a seeded round-robin over sets, so a
    sample drawn from the head of the queue spreads over sets instead of
    clumping in one."""
    pools = parse_pools(pools_path)
    decks = parse_generated_decks(decks_path)
    if len(pools) != len(decks):
        raise SystemExit(f"corpus misalignment: {len(pools)} pools vs {len(decks)} decks")

    by_set: dict[str, list[int]] = {}
    for i, (pool, deck) in enumerate(zip(pools, decks)):
        if pool.set_code == deck.set_code:
            by_set.setdefault(pool.set_code, []).append(i)
    for v in by_set.values():
        rng.shuffle(v)
    set_order = sorted(by_set)
    rng.shuffle(set_order)

    queue = [by_set[s][depth]
             for depth in range(max((len(v) for v in by_set.values()), default=0))
             for s in set_order if depth < len(by_set[s])]
    return pools, decks, queue


def resolve_context(book: CardBook, pools, decks, idx: int) -> dict | None:
    """The (pool, deck) context at line ``idx``; None unless every card resolves
    and the pool holds a card the deck did not take."""
    pool = pools[idx].cards
    deck = nonbasic(decks[idx].cards)
    if any(book.get(n) is None for n in pool) or any(book.get(n) is None for n in deck):
        return None
    avail = Counter(pool) - Counter(deck)
    if not avail:
        return None
    return {
        "cid": idx,
        "set_code": pools[idx].set_code,
        "deck": deck,
        "avail": avail,
        "main": main_colors(book, deck),
    }
