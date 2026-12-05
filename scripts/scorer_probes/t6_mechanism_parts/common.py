"""What every T6 probe reads: the scorer and its bank of distinct decks
(``Ctx``), the deck sample with the full model's scores of it, and the
score-fidelity row P1 and P3 report for edited decks."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import islice
from pathlib import Path

import numpy as np
from _lib import corpora
from _lib.stats import pearson, spearman
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import DeckBank

SEED = 42
SAMPLE_LINES = 700          # deck_A of the first N match lines feeds the sample


class Ctx:
    """What the probes share: the scorer, the bank of distinct decks, batching,
    the rng, the input files and the validation matches P1 reads."""

    def __init__(self, args):
        self.probe = pl.Probe.from_args(args, device=args.device)
        self.match_file: Path = args.match_file
        self.text_pca: Path = args.text_pca
        self.winnability_labels: Path = args.winnability_labels
        self.model = self.probe.model
        self.device = self.probe.device
        self.d_model = self.probe.d_model
        self.pooled_vector_dim = self.d_model - pl.FC
        self.batch = args.batch
        self.rng = np.random.default_rng(SEED)
        self.bank = DeckBank(self.probe.embedding)
        self.validation_matches: pl.MatchIndex | None = None

    @cached_property
    def labels(self) -> dict:
        """The winnability labels of ``winnability_labels``."""
        return corpora.load_winnability_labels(self.winnability_labels)

    def mats(self, which: list[int], transform=None) -> list[np.ndarray]:
        """Raw matrices of bank decks ``which``, each passed through ``transform``."""
        return [self.bank.matrix(i) if transform is None else transform(self.bank.matrix(i))
                for i in which]

    def score(self, mats: list[np.ndarray], per_batch=None) -> np.ndarray:
        """Score raw matrices; ``per_batch(cards, mask)`` runs after each batch
        with its padded inputs, so hook consumers can align their captures."""
        return self.probe.score_matrices(mats, self.batch, on_batch=per_batch)


@dataclass(frozen=True)
class DeckSample:
    """The deck sample: the distinct decks' bank indices, their nonbasic
    sizes and full-model scores, the match lines read and the decks dropped
    for an unembeddable card."""

    decks: list[int]
    sizes: np.ndarray
    scores: np.ndarray
    lines_read: int
    dropped: int

    def head(self, n: int) -> tuple[list[int], np.ndarray]:
        """The first ``n`` decks and their full-model scores."""
        return self.decks[:n], self.scores[:n]


def build_sample(ctx: Ctx, n_decks: int) -> tuple[list[int], int, int]:
    """First ``n_decks`` distinct, fully-embeddable deck_A of the first 700 lines.

    Returns (deck indices into ``ctx.bank``, match lines read, decks dropped).
    """
    dropped = 0

    def make(d: pl.MatchDeck):
        nonlocal dropped
        i = ctx.bank.add(d.cards)
        dropped += i is None
        return None if i is None else (d.line, i)

    decks = pl.match_decks([ctx.match_file], sides="A", lines=SAMPLE_LINES)
    picked = list(islice(pl.sample_match_decks(decks, make=make), n_decks))
    lines_read = picked[-1][0] + 1 if len(picked) == n_decks else SAMPLE_LINES
    return [i for _, i in picked], lines_read, dropped


def load_sample(ctx: Ctx, n_decks: int) -> DeckSample:
    """The deck sample, scored by the full model and reported; exits without a deck."""
    decks, lines_read, dropped = build_sample(ctx, n_decks)
    print(f"\ndeck sample: {len(decks)} distinct deck_A from the first "
          f"{lines_read} match lines ({dropped} dropped for unembeddable cards); "
          f"{len(ctx.bank.emb)} distinct cards; "
          f"{len(ctx.bank.missing)} card names unembeddable")
    if not decks:
        raise SystemExit("no usable decks")
    sizes = np.array([len(ctx.bank.keys[i]) for i in decks])
    print(f"nonbasic deck sizes: min {sizes.min()}, median {np.median(sizes):.0f}, "
          f"max {sizes.max()}")

    scores = ctx.score(ctx.mats(decks))
    print(f"full-model scores: mean {scores.mean():.4f}  "
          f"std {scores.std():.4f}  "
          f"range [{scores.min():.4f}, {scores.max():.4f}]")
    return DeckSample(decks, sizes, scores, lines_read, dropped)


def fidelity(s: np.ndarray, ref: np.ndarray) -> dict:
    """How closely the scores ``s`` of edited decks follow the full model's ``ref``."""
    return {"pearson_vs_full": pearson(s, ref),
            "spearman_vs_full": spearman(s, ref),
            "mean_abs_dscore": float(np.abs(s - ref).mean()),
            "max_abs_dscore": float(np.abs(s - ref).max()),
            "score_mean": float(s.mean()),
            "score_std": float(s.std())}
