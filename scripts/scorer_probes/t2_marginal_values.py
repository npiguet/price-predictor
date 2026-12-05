"""T2: per-card marginal value under the production sealed scorer.

Two complementary measurements, both written to one per-card CSV:

Stage 1 -- leave-one-out (LOO) in *realistic* contexts.
    For each collected deck D (non-basic cards only) score D and every D\\{c_i}.
    delta_i = s(D) - s(D\\{c_i}) is the card's raw marginal contribution; the
    within-deck centred value drel_i = delta_i - mean_j(delta_j) removes the
    deck-size effect exactly (every variant has the same card count, so the
    "one card fewer" component is common to all i and cancels).

Stage 2 -- standardized swap-in value on fixed contexts.
    40 fixed two-colour forge-best context decks (10 colour pairs x 4 sets).
    In each, the "median-LOO-delta" nonland card slot is the replaceable slot. For a
    card c eligible in that context (its colour flags fit the pair),
    v_swap(c, D) = s(D[slot -> c]) - s(D). v_swap(c) averages over contexts.

Read-only w.r.t. the repo and Y:. GPU-friendly; --smoke runs tiny on CPU.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _domain.card import Card
from _domain.card_features import card_features
from _lib import corpora
from _lib.csvio import write_csv
from _lib.probe_run import add_out_dir_argument, run_probe
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import DetBlock, Preset

from price_predictor.domain.value_objects import WUBRG
from sealed.domain import card_embedding_layout as layout

OUT_NAME = "t2_card_values.csv"
SMOKE_OUT_NAME = "t2_card_values_smoke.csv"

KEEP_METHODS = ("forge-best", "forge-3sub", "forge-8sub", "gen3-256", "gen4-512", "gen5")
CONTEXT_METHOD = "forge-best"

PAIRS = [
    ("W", "U"), ("W", "B"), ("W", "R"), ("W", "G"),
    ("U", "B"), ("U", "R"), ("U", "G"),
    ("B", "R"), ("B", "G"), ("R", "G"),
]

MIN_DECK_CARDS = 15         # skip degenerate / truncated decks (~3% of forge-* builds)
MAX_DECK_CARDS = 60
CONTEXT_MIN_CARDS = 21      # contexts must sit in the training-distribution shape
CONTEXT_MAX_CARDS = 26
CONTEXT_MIN_NONLANDS = 4      # a context's median-LOO slot is picked among its nonland cards
LOO_GROUP = 128             # decks per scoring group (memory-bounded)
SWAP_CHUNK = 2048           # swapped matrices built per scoring call
PER_METHOD_FLOOR = 400      # decks collected per method, at the least
PROGRESS_EVERY = 5000       # cards between metadata progress lines


@dataclass(frozen=True)
class Scoring:
    """The scorer and the batch size every scoring call uses."""

    probe: pl.Probe
    batch: int

    def score(self, mats: list[np.ndarray]) -> np.ndarray:
        return self.probe.score_matrices(mats, batch_size=self.batch)


def collect_decks(match_files: list[Path], per_method_cap: int, max_lines: int | None = None):
    """Distinct decks of every kept method, capped per method. -> {method: [MatchDeck]}"""
    per_method: dict[str, list[pl.MatchDeck]] = {m: [] for m in KEEP_METHODS}
    quota = pl.DeckQuota(per_method_cap,
                         group=lambda d: d.method if d.method in per_method else None)
    for d in pl.sample_match_decks(pl.match_decks(match_files, lines=max_lines), quota):
        per_method[d.method].append(d)
        if all(len(v) >= per_method_cap for v in per_method.values()):
            break
    print("collected:", {m: len(v) for m, v in per_method.items()}, flush=True)
    return per_method


def round_robin(per_method: dict[str, list], total_cap: int):
    """Interleave methods so the LOO sample is balanced. -> [MatchDeck]"""
    buckets = [per_method.get(m, []) for m in KEEP_METHODS]
    depth = max(map(len, buckets), default=0)
    return [b[i] for i in range(depth) for b in buckets if i < len(b)][:total_cap]


def deck_color_identity(mat: np.ndarray) -> frozenset:
    """Union of pip colours over the deck's nonland cards (non-land rows)."""
    nonlands = ~pl.land_mask(mat)
    if not nonlands.any():
        return frozenset()
    pips = mat[nonlands, -pl.FC:][:, layout.COLOR_PIPS]
    present = pips.sum(axis=0) > 0
    return frozenset(c for c, f in zip(WUBRG, present) if f)


def build_deck_matrix(probe: pl.Probe, deck: list[str]):
    """(names, matrix) for the non-basic part of a deck, or None if unresolvable."""
    names = pl.nonbasic(deck)
    if not (MIN_DECK_CARDS <= len(names) <= MAX_DECK_CARDS):
        return None
    mat = probe.deck_matrix_or_none(names)
    return None if mat is None else (names, mat)


def loo_matrices(mat: np.ndarray, rows=None) -> list[np.ndarray]:
    """The deck, then the deck without each of ``rows`` (every row when None)."""
    idx = np.arange(mat.shape[0]) if rows is None else np.asarray(rows)
    return [mat] + [np.delete(mat, i, axis=0) for i in idx]


def loo_deltas(scoring: Scoring, mat: np.ndarray, rows: np.ndarray | None = None):
    """(base_score, deltas) where deltas[k] = s(D) - s(D minus rows[k])."""
    s = scoring.score(loo_matrices(mat, rows))
    return float(s[0]), s[0] - s[1:]


@dataclass
class LooTally:
    """A card's leave-one-out sums over the decks holding it."""

    drel: float = 0.0
    delta: float = 0.0
    n: int = 0
    deck_score: float = 0.0

    def add(self, drel: float, delta: float, deck_score: float) -> None:
        self.drel += drel
        self.delta += delta
        self.n += 1
        self.deck_score += deck_score


@dataclass
class LooRun:
    """Stage 1's per-card tallies and its deck and forward-pass counts."""

    scoring: Scoring
    n_decks: int
    acc: dict[str, LooTally] = field(default_factory=lambda: defaultdict(LooTally))
    n_ok: int = 0
    n_skip: int = 0
    n_fwd: int = 0
    t0: float = field(default_factory=time.time)

    def tally(self, names: list[str], scores: np.ndarray) -> None:
        """One deck's scores, the deck first, then without each card."""
        base = float(scores[0])
        deltas = base - scores[1:]
        drel = deltas - deltas.mean()
        for name, d, dr in zip(names, deltas, drel):
            self.acc[name].add(float(dr), float(d), base)
        self.n_ok += 1

    def group(self, decks) -> bool:
        """Score one group of decks; False when none of it resolves."""
        prepared = [b for b in (build_deck_matrix(self.scoring.probe, d.cards) for d in decks)
                    if b is not None]
        self.n_skip += len(decks) - len(prepared)
        if not prepared:
            return False
        mats = [m for _, mat in prepared for m in loo_matrices(mat)]
        scores = self.scoring.score(mats)
        self.n_fwd += len(mats)
        pos = 0
        for names, mat in prepared:
            self.tally(names, scores[pos:pos + 1 + mat.shape[0]])
            pos += 1 + mat.shape[0]
        return True

    def progress(self, done: int) -> None:
        el = time.time() - self.t0
        print(f"  LOO {done}/{self.n_decks} decks  ok={self.n_ok} skip={self.n_skip} "
              f"fwd={self.n_fwd}  {el:.0f}s  ({self.n_fwd / max(el, 1e-6):.0f} fwd/s)",
              flush=True)


def stage1_loo(scoring: Scoring, decks) -> dict[str, LooTally]:
    run = LooRun(scoring, len(decks))
    for start in range(0, len(decks), LOO_GROUP):
        group = decks[start:start + LOO_GROUP]
        if run.group(group):
            run.progress(start + len(group))
    print(f"stage 1 done: {run.n_ok} decks, {run.n_skip} skipped, {run.n_fwd} forwards, "
          f"{len(run.acc)} distinct cards, {time.time() - run.t0:.0f}s", flush=True)
    return run.acc


@dataclass(frozen=True)
class SwapContext:
    """A fixed two-colour context deck and its median-LOO-delta nonland card slot."""

    pair: str
    pair_set: frozenset[str]
    set_code: str
    matrix: np.ndarray
    slot: int
    base: float


class PairBuckets:
    """Context decks by colour pair, at most ``per_pair`` each, one per set."""

    def __init__(self, per_pair: int):
        self.per_pair = per_pair
        self.buckets: dict[tuple, list] = {p: [] for p in PAIRS}

    def full(self) -> bool:
        return all(len(v) >= self.per_pair for v in self.buckets.values())

    def pair_of(self, mat: np.ndarray) -> tuple[str, ...] | None:
        """The deck's colour pair; None off the context shape or not two colours."""
        if not (CONTEXT_MIN_CARDS <= mat.shape[0] <= CONTEXT_MAX_CARDS):
            return None
        ident = deck_color_identity(mat)
        return tuple(c for c in WUBRG if c in ident) if len(ident) == 2 else None

    def offer(self, set_code: str, names: list[str], mat: np.ndarray) -> None:
        pair = self.pair_of(mat)
        bucket = self.buckets[pair] if pair else None
        if bucket is None or len(bucket) >= self.per_pair:
            return
        if all(s != set_code for s, _, _ in bucket):
            bucket.append((set_code, names, mat))


def swap_context(scoring: Scoring, pair: tuple, deck: tuple) -> SwapContext | None:
    """The context with its median-LOO-delta nonland card slot; None with too few nonland cards."""
    set_code, names, mat = deck
    nonlands = np.flatnonzero(~pl.land_mask(mat))
    if len(nonlands) < CONTEXT_MIN_NONLANDS:
        return None
    base, deltas = loo_deltas(scoring, mat, nonlands)
    order = np.argsort(deltas, kind="stable")
    mid = order[len(order) // 2]
    slot = int(nonlands[mid])
    print(f"  context {''.join(pair)} {set_code} n={mat.shape[0]} "
          f"base={base:+.4f} slot={slot} ({names[slot]}) "
          f"med_delta={float(deltas[mid]):+.4f}", flush=True)
    return SwapContext("".join(pair), frozenset(pair), set_code, mat, slot, base)


def pick_contexts(scoring: Scoring, forge_best, per_pair: int) -> list[SwapContext]:
    """Choose per_pair context decks per colour pair, each from a different set."""
    buckets = PairBuckets(per_pair)
    n_seen = 0
    for d in forge_best:
        if buckets.full():
            break
        built = build_deck_matrix(scoring.probe, d.cards)
        n_seen += 1
        if built is not None:
            buckets.offer(d.set_code, *built)
    contexts = [swap_context(scoring, pair, deck)
                for pair in PAIRS for deck in buckets.buckets[pair]]
    contexts = [c for c in contexts if c is not None]
    print(f"picked {len(contexts)} contexts from {n_seen} forge-best decks", flush=True)
    return contexts


def n_obs(rec: dict) -> float:
    """Games a card was in deck for: its in-deck wins plus losses."""
    return (rec.get("wins_when_in_deck") or 0.0) + (rec.get("losses_when_in_deck") or 0.0)


@dataclass
class Universe:
    """The cards stage 2 swaps in, with their embeddings and colour flags, and
    how many offered cards had no embedding or were lands."""

    names: list[str] = field(default_factory=list)
    embs: list[np.ndarray] = field(default_factory=list)
    colors: list[frozenset] = field(default_factory=list)
    n_missing: int = 0
    n_land: int = 0

    def offer(self, name: str, emb: np.ndarray | None) -> None:
        if emb is None:
            self.n_missing += 1
        elif layout.is_land_embedding(emb):
            self.n_land += 1
        else:
            self.names.append(name)
            self.embs.append(emb.astype(np.float32))
            self.colors.append(layout.card_colors(emb))


def build_universe(probe: pl.Probe, wr: dict, min_obs: int, limit: int | None) -> Universe:
    """Non-land cards with enough empirical observations and a resolvable embedding."""
    scored = sorted((-n_obs(rec), name) for name, rec in wr.items() if n_obs(rec) >= min_obs)
    universe = Universe()
    for _neg, name in scored:
        if limit and len(universe.names) >= limit:
            break
        universe.offer(name, probe.embedding(name))
    print(f"universe: {len(universe.names)} cards (min_obs={min_obs}; "
          f"{universe.n_missing} unresolvable, {universe.n_land} lands dropped)", flush=True)
    return universe


@dataclass
class SwapTally:
    """Stage 2's per-card sums of v_swap and context counts, aligned with the
    universe's names."""

    names: list[str]
    v_sum: np.ndarray
    v_cnt: np.ndarray

    @classmethod
    def empty(cls, names: list[str]) -> SwapTally:
        return cls(names, np.zeros(len(names)), np.zeros(len(names), dtype=np.int32))

    def covered(self) -> np.ndarray:
        """The mean v_swap of every card swapped into at least one context."""
        seen = self.v_cnt > 0
        return self.v_sum[seen] / self.v_cnt[seen]


def eligible(contexts: list[SwapContext], universe: Universe, swap_cap: int) -> list[list[int]]:
    """Per context, the universe cards swapped into it: each card goes to the
    first ``swap_cap`` contexts whose pair covers its colour flags."""
    per_context: list[list[int]] = [[] for _ in contexts]
    n_ineligible = 0
    for ci, cc in enumerate(universe.colors):
        fits = [k for k, ctx in enumerate(contexts) if cc <= ctx.pair_set][:swap_cap]
        for k in fits:
            per_context[k].append(ci)
        n_ineligible += not fits
    print(f"eligibility: {n_ineligible} cards have no eligible context "
          f"(3+ colours); total swaps = {sum(len(x) for x in per_context)}", flush=True)
    return per_context


def swap_into(scoring: Scoring, ctx: SwapContext, universe: Universe,
              chunk: list[int]) -> np.ndarray:
    """``chunk``'s v_swap in ``ctx``: the score with each card in its slot, less the base."""
    mats = []
    for ci in chunk:
        m = ctx.matrix.copy()
        m[ctx.slot] = universe.embs[ci]
        mats.append(m)
    return scoring.score(mats) - ctx.base


def stage2_swap(scoring: Scoring, contexts: list[SwapContext], universe: Universe,
                swap_cap: int) -> SwapTally:
    tally = SwapTally.empty(universe.names)
    if not contexts:
        print("no contexts available -- skipping stage 2", flush=True)
        return tally
    per_context = eligible(contexts, universe, swap_cap)
    t0 = time.time()
    done = 0
    total = sum(len(x) for x in per_context)
    for k, (ctx, cand) in enumerate(zip(contexts, per_context)):
        if not cand:
            continue
        for lo in range(0, len(cand), SWAP_CHUNK):
            chunk = cand[lo:lo + SWAP_CHUNK]
            tally.v_sum[chunk] += swap_into(scoring, ctx, universe, chunk)
            tally.v_cnt[chunk] += 1
            done += len(chunk)
        el = time.time() - t0
        print(f"  swap ctx {k + 1}/{len(contexts)} {ctx.pair}/{ctx.set_code} "
              f"cards={len(cand)}  {done}/{total}  {el:.0f}s "
              f"({done / max(el, 1e-6):.0f} fwd/s)", flush=True)
    return tally


DET_COLUMNS = ["det_is_land", "pips_w", "pips_u", "pips_b", "pips_r", "pips_g",
               "generic", "mv", "colors", "det_power", "det_toughness", "produces_any"]

FEAT_KEYS = ["is_creature", "is_land", "is_instant", "is_sorcery", "is_artifact",
             "is_enchantment", "is_planeswalker", "is_aura", "is_equipment",
             "power", "toughness", "has_evasion", "has_flying", "combat_kw_count",
             "is_removal", "draws_cards", "vanilla"]

LABEL_KEYS = ["shrunk_play_score", "shrunk_draw_score", "shrunk_played_rate",
              "shrunk_cast_lift"]

COLUMNS = (
    ["name", "n_loo_contexts", "v_loo_rel", "v_loo_raw", "mean_deck_score",
     "n_swap_contexts", "v_swap"]
    + DET_COLUMNS
    + FEAT_KEYS
    + LABEL_KEYS
    + ["n_obs", "rarity", "release_year", "printings_count"]
)


def det_cells(det: DetBlock) -> list:
    """The ``DET_COLUMNS`` values of a card's deterministic block."""
    return [float(det.is_land), *det.pips, det.generic, det.mana_value, det.n_colours,
            det.power, det.toughness, det.produces_any]


def load_rarity_map(all_printings: Path, all_prices: Path):
    try:
        from price_predictor.infrastructure.mtgjson_loader import build_printing_data_map
        metadata, _prices = build_printing_data_map(all_printings, all_prices)
        print(f"rarity metadata: {len(metadata)} names", flush=True)
        return metadata
    # Missing files, a schema change, OOM: blank columns are fine.
    except (OSError, KeyError, ValueError, MemoryError) as exc:
        print(f"rarity metadata unavailable ({type(exc).__name__}: {exc})", flush=True)
        return {}


def csv_cell(v):
    """CSV-safe scalar: bools -> 0/1, floats rounded, None or non-finite -> ''."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if not np.isfinite(f):
        return ""
    return round(f, 6)


def cells(columns: list[str], values) -> dict:
    return {c: csv_cell(v) for c, v in zip(columns, values)}


def loo_cells(a: LooTally | None) -> dict:
    if a is None:
        return {"n_loo_contexts": 0}
    return {"n_loo_contexts": a.n,
            **cells(["v_loo_rel", "v_loo_raw", "mean_deck_score"],
                    [a.drel / a.n, a.delta / a.n, a.deck_score / a.n])}


def label_cells(rec: dict | None) -> dict:
    if not rec:
        return {}
    return {**cells(LABEL_KEYS, [rec.get(k) for k in LABEL_KEYS]), "n_obs": int(n_obs(rec))}


def rarity_cells(pdata) -> dict:
    if pdata is None:
        return {}
    return {"rarity": getattr(pdata, "rarity", ""),
            "release_year": getattr(pdata, "cheapest_printing_year", ""),
            "printings_count": getattr(pdata, "printings_count", "")}


@dataclass(frozen=True)
class Tallies:
    """Both stages' per-card results."""

    loo: dict[str, LooTally]
    swap: SwapTally


class RowBuilder:
    """One CSV row per card, counting the cards without an embedding or text."""

    def __init__(self, probe: pl.Probe, tallies: Tallies, wr: dict, rarity: dict):
        self.probe, self.tallies, self.wr, self.rarity = probe, tallies, wr, rarity
        self.swap_idx = {n: i for i, n in enumerate(tallies.swap.names)}
        self.n_no_emb = self.n_no_text = 0

    def swap_cells(self, name: str) -> dict:
        swap, i = self.tallies.swap, self.swap_idx.get(name)
        if i is None or swap.v_cnt[i] == 0:
            return {"n_swap_contexts": 0}
        return {"n_swap_contexts": int(swap.v_cnt[i]),
                "v_swap": csv_cell(swap.v_sum[i] / swap.v_cnt[i])}

    def det_cells(self, name: str) -> dict:
        emb = self.probe.embedding(name)
        self.n_no_emb += emb is None
        return {} if emb is None else cells(DET_COLUMNS, det_cells(DetBlock.of(emb)))

    def feat_cells(self, name: str) -> dict:
        text = self.probe.locator.load_text(name)
        self.n_no_text += text is None
        if text is None:
            return {}
        feats = card_features(Card(text))
        return cells(FEAT_KEYS, [feats[k] for k in FEAT_KEYS])

    def row(self, name: str) -> dict:
        return {"name": name, **loo_cells(self.tallies.loo.get(name)), **self.swap_cells(name),
                **self.det_cells(name), **self.feat_cells(name),
                **label_cells(self.wr.get(name)), **rarity_cells(self.rarity.get(name))}


def each_with_progress(names: list[str], every: int, label: str):
    """``names`` in order, printing ``label i/total`` before every ``every``-th."""
    for i, name in enumerate(names):
        if i and i % every == 0:
            print(f"  {label} {i}/{len(names)}", flush=True)
        yield name


def write_rows(out: Path, probe: pl.Probe, tallies: Tallies, labels: tuple[dict, dict]) -> None:
    """The CSV over every card either stage measured; ``labels`` are the win
    rates and the rarity metadata."""
    builder = RowBuilder(probe, tallies, *labels)
    all_names = sorted(set(tallies.loo) | set(tallies.swap.names))
    rows = [builder.row(name) for name in each_with_progress(all_names, PROGRESS_EVERY,
                                                               "metadata")]
    write_csv(out, rows, COLUMNS)
    print(f"wrote {out} -- {len(rows)} rows "
          f"({builder.n_no_emb} without embedding, {builder.n_no_text} without card text)",
          flush=True)


SIZES = {
    "loo_decks": Preset(3500, 30),
    "universe_limit": Preset(None, 200),
    "contexts_per_pair": Preset(4, 1),
    "device": Preset(None, "cpu"),
    "batch": Preset(1024, 256),
    "max_lines": Preset(None, 4000),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    pl.add_scorer_arguments(ap)
    pl.add_match_files_argument(ap)
    ap.add_argument("--all-printings", type=Path, required=True,
                    help="MTGJSON AllPrintings.json, for the rarity columns.")
    ap.add_argument("--all-prices", type=Path, required=True,
                    help="MTGJSON AllPricesToday.json, read beside AllPrintings.")
    add_out_dir_argument(ap)
    ap.add_argument("--loo-decks", type=int, default=None)
    ap.add_argument("--swap-cap", type=int, default=8)
    ap.add_argument("--min-obs", type=int, default=30)
    ap.add_argument("--out", type=Path, default=None,
                    help=f"Output file (default: {OUT_NAME} in --out-dir, "
                         f"{SMOKE_OUT_NAME} with --smoke).")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--contexts-per-pair", type=int, default=None)
    ap.add_argument("--universe-limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny CPU run: 30 decks, 200 cards, 1 context per pair")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def stage2(args: argparse.Namespace, scoring: Scoring, per_method: dict, wr: dict) -> SwapTally:
    print("--- stage 2: fixed contexts ---", flush=True)
    contexts = pick_contexts(scoring, per_method.get(CONTEXT_METHOD, []), args.contexts_per_pair)
    universe = build_universe(scoring.probe, wr, args.min_obs, args.universe_limit)
    swap = stage2_swap(scoring, contexts, universe, args.swap_cap)
    vals = swap.covered()
    if len(vals):
        print(f"v_swap: {len(vals)} cards, mean={vals.mean():+.4f} sd={vals.std():.4f} "
              f"range=[{vals.min():+.4f}, {vals.max():+.4f}]", flush=True)
    return swap


def run(args: argparse.Namespace) -> None:
    pl.apply_presets(args, SIZES)
    if args.out is None:
        args.out = args.out_dir / (SMOKE_OUT_NAME if args.smoke else OUT_NAME)

    t_start = time.time()
    print(f"t2_marginal_values: loo_decks={args.loo_decks} swap_cap={args.swap_cap} "
          f"min_obs={args.min_obs} smoke={args.smoke}", flush=True)

    probe = pl.Probe.from_args(args, device=args.device)
    print(f"scorer on {probe.device}, d_model={probe.d_model}", flush=True)
    scoring = Scoring(probe, args.batch)
    wr = corpora.load_winnability_labels(args.winnability_labels)
    print(f"winnability labels: {len(wr)} cards", flush=True)

    per_method = collect_decks(args.match_files, max(args.loo_decks, PER_METHOD_FLOOR),
                               args.max_lines)
    loo_decks = round_robin(per_method, args.loo_decks)
    print(f"LOO sample: {len(loo_decks)} decks", flush=True)

    print("--- stage 1: leave-one-out ---", flush=True)
    loo = stage1_loo(scoring, loo_decks)
    swap = stage2(args, scoring, per_method, wr)

    print("--- metadata + output ---", flush=True)
    rarity = load_rarity_map(args.all_printings, args.all_prices)
    write_rows(args.out, probe, Tallies(loo, swap), (wr, rarity))
    print(f"total {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
