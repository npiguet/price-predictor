"""R6 (c) — what each of the 8 pool queries attends to.

``_MultiQueryAttentionPool`` discards the attention weights, so this script
re-runs the pool by hand from the loaded model's own modules: the same
``kv_proj`` slice per query, the same learned query vector, the same shared
``nn.MultiheadAttention``, but with ``need_weights=True``. The pooled output
is checked against ``model.encode`` so the replay is provably the real thing.

Token positions are bucketed by the converted-text line they came from
(``mana cost:`` value, ``types:`` value, ``power toughness:`` value,
``static:`` value = keywords, every other ability line = body, and the
field-label words themselves).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _domain.card import Card, Line  # noqa: E402
from _lib.jsonio import write_json  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402

N_CARDS = 320
SAMPLE_SEED = 42
BUCKETS = ("cost", "types", "pt", "keyword", "body", "label")
# The bucket of each line key; every other line is body, and the key words
# themselves are label.
LINE_BUCKETS = {"mana cost": "cost", "types": "types", "power toughness": "pt",
                "static": "keyword"}
MIN_TOKEN_COUNT = 8     # occurrences a token needs before its mean weight is ranked
N_TOP_TOKENS = 12


def normalize_text(stripped: str) -> str:
    """Name-stripped text with the tokenizer's implicit ``mana cost: none``."""
    lines = cc.lines(stripped)
    if not Card.of(stripped).values("mana cost"):
        lines.append("mana cost: none")
    return "\n".join(lines)


def line_bucket(line: str) -> str:
    return LINE_BUCKETS.get(Line.parse(line).key, "body")


_NONE_COST = ["mana", "cost", ":", "none"]


def _frag(fragment: str, tokenizer) -> list[str]:
    """Tokens of a text fragment, minus the tokenizer's implicit cost line.

    ``MtgTokenizer.tokenize`` appends ``mana cost: none`` to any input that
    has no ``mana cost:`` line, so a per-line replay has to strip it back off.
    """
    toks = tokenizer.tokenize(fragment)
    if "mana cost:" not in fragment.lower():
        assert toks[-4:] == _NONE_COST, toks
        toks = toks[:-4]
    return toks


def token_buckets(text: str, tokenizer) -> list[str] | None:
    """Per-token bucket labels, or None when the line-wise split disagrees."""
    labels: list[str] = []
    toks: list[str] = []
    for line in text.splitlines():
        head, sep, tail = line.partition(":")
        bucket = line_bucket(line)
        head_toks = _frag(head + sep, tokenizer) if sep else []
        tail_toks = _frag(tail if sep else line, tokenizer)
        toks.extend(head_toks + tail_toks)
        labels.extend(["label"] * len(head_toks) + [bucket] * len(tail_toks))
    if tuple(toks) != tuple(tokenizer.tokenize(text)):
        return None
    return labels


@torch.no_grad()
def pool_attention(runner: pl.EncoderRunner, texts: list[str]):
    """``(attn, pooled)`` — attn is ``(B, 8, T)``, pooled ``(B, 512)``."""
    tok, dev = runner.tokenizer, runner.device
    encoded = [tok.encode(t, runner.max_seq_len) for t in texts]
    ids = torch.tensor([e[0] for e in encoded], dtype=torch.long, device=dev)
    mask = torch.tensor([e[1] for e in encoded], dtype=torch.long, device=dev)
    model = runner.model
    x = model.token_encoder(ids)
    enc = model.card_encoder.encoder(x, src_key_padding_mask=(mask == 0))
    pool = model.card_encoder.attn_pool
    kv = pool.kv_proj(enc).view(len(texts), enc.size(1), pool.n_pool_queries,
                                pool.head_dim)
    kpm = mask == 0
    attns, outs = [], []
    for k in range(pool.n_pool_queries):
        q = pool.queries[:, k:k + 1, :].expand(len(texts), -1, -1)
        kv_k = kv[:, :, k, :]
        out, w = pool.attn(q, kv_k, kv_k, key_padding_mask=kpm,
                           need_weights=True, average_attn_weights=True)
        attns.append(w.squeeze(1))
        outs.append(out.squeeze(1))
    return torch.stack(attns, dim=1).cpu().numpy(), torch.cat(outs, -1).cpu().numpy()


def stratified_sample(join: pd.DataFrame) -> tuple[list[int], dict[int, str]]:
    """``(rows, kind of each row)``: a deliberately mixed sample of up to
    ``N_CARDS`` cards, an equal share each of creatures, spells, lands and
    other permanents."""
    rng = np.random.default_rng(SAMPLE_SEED)
    strata = {
        "creature": pl.num(join, "is_creature", 0) > 0,
        "spell": (pl.num(join, "is_instant", 0) > 0) | (pl.num(join, "is_sorcery", 0) > 0),
        "land": pl.num(join, "is_land", 0) > 0,
    }
    strata["other"] = ~(strata["creature"] | strata["spell"] | strata["land"])
    picks: list[int] = []
    per = N_CARDS // len(strata)
    for m in strata.values():
        idx = np.flatnonzero(m)
        picks.extend(rng.choice(idx, size=min(per, len(idx)), replace=False))
    kind_of = {i: k for k, m in strata.items() for i in np.flatnonzero(m)}
    return sorted(set(picks)), kind_of


@dataclass
class TokenisedCards:
    """The sampled cards whose line-wise tokenisation matches the whole text's
    and fits the encoder: text, per-token buckets, kind and name, index-aligned."""

    texts: list[str] = field(default_factory=list)
    buckets: list[list[str]] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    dropped: int = 0


def tokenised_cards(join: pd.DataFrame, sample: tuple[list[int], dict[int, str]],
                    runner: pl.EncoderRunner) -> TokenisedCards:
    """The ``sample`` (:func:`stratified_sample`) tokenised for the replay."""
    picks, kind_of = sample
    cards = TokenisedCards()
    for i in picks:
        text = normalize_text(join.loc[i, "text"])
        b = token_buckets(text, runner.tokenizer)
        if b is None or len(b) > runner.max_seq_len:
            cards.dropped += 1
            continue
        cards.texts.append(text)
        cards.buckets.append(b)
        cards.kinds.append(kind_of[i])
        cards.names.append(join.loc[i, "name"])
    return cards


def card_attention(attn: np.ndarray, c: int, t: int) -> np.ndarray:
    """Card ``c``'s ``(queries, t)`` attention over its ``t`` real tokens, each row renormalised."""
    a = attn[c, :, :t]
    return a / a.sum(axis=1, keepdims=True)


class AttentionStats:
    """Per-query attention statistics accumulated card by card: the mass on
    each line bucket, each bucket's token share, the entropy (raw and
    normalised by log T) and top-1 mass, and the mass and count of each token."""

    def __init__(self, n_q: int) -> None:
        self.n_q = n_q
        self.mass = np.zeros((n_q, len(BUCKETS)))
        self.counts = np.zeros(len(BUCKETS))
        self.ent: list[list[float]] = [[] for _ in range(n_q)]
        self.ent_norm: list[list[float]] = [[] for _ in range(n_q)]
        self.top1: list[list[float]] = [[] for _ in range(n_q)]
        self.tok_mass: list[Counter] = [Counter() for _ in range(n_q)]
        self.tok_freq: Counter = Counter()
        self.per_card_rows: list[dict] = []

    def add(self, a: np.ndarray, b: list[str], toks: list[str], card: dict) -> None:
        """One card: its renormalised attention ``a``, token buckets ``b`` and
        tokens ``toks``; ``card`` leads its per-card row."""
        t = len(b)
        for bi, name in enumerate(BUCKETS):
            sel = np.array([x == name for x in b])
            if sel.any():
                self.mass[:, bi] += a[:, sel].sum(axis=1)
        self.counts += [sum(1 for x in b if x == name) / t for name in BUCKETS]
        for k in range(self.n_q):
            self._add_query(k, a[k], toks)
        self.tok_freq.update(toks)
        self.per_card_rows.append({**card, "n_tok": t,
                                   **{f"ent{k}": self.ent[k][-1] for k in range(self.n_q)}})

    def _add_query(self, k: int, a_k: np.ndarray, toks: list[str]) -> None:
        t = len(a_k)
        p = np.clip(a_k, 1e-12, None)
        h = float(-(p * np.log(p)).sum())
        self.ent[k].append(h)
        self.ent_norm[k].append(h / np.log(t) if t > 1 else 0.0)
        self.top1[k].append(float(a_k.max()))
        for tk_str, w in zip(toks, a_k):
            self.tok_mass[k][tk_str] += float(w)

    def bucket_share(self, n: int) -> pd.DataFrame:
        """Mean attention mass per bucket and query, then the buckets' token share."""
        share = pd.DataFrame(self.mass / n, columns=list(BUCKETS))
        share.insert(0, "query", range(self.n_q))
        share.loc[len(share)] = ["token-share", *(self.counts / n)]
        return share

    def entropy_table(self) -> pd.DataFrame:
        return pd.DataFrame({
            "query": range(self.n_q),
            "mean_entropy": [float(np.mean(e)) for e in self.ent],
            "mean_entropy_norm": [float(np.mean(e)) for e in self.ent_norm],
            "mean_top1_mass": [float(np.mean(t)) for t in self.top1],
        })

    def top_tokens(self) -> pd.DataFrame:
        """Per query, the tokens with the highest mean attention weight (the
        uniform share they would get by chance is the same for all), among
        tokens seen at least ``MIN_TOKEN_COUNT`` times."""
        rows = []
        for k in range(self.n_q):
            lift = {tk_str: m_ / self.tok_freq[tk_str] for tk_str, m_ in self.tok_mass[k].items()
                    if self.tok_freq[tk_str] >= MIN_TOKEN_COUNT}
            best = sorted(lift.items(), key=lambda kv: -kv[1])[:N_TOP_TOKENS]
            rows.append({"query": k, "top_tokens": ", ".join(
                f"{t}({v:.3f})" for t, v in best)})
        return pd.DataFrame(rows)


def query_correlation(attn: np.ndarray, buckets: list[list[str]]) -> np.ndarray:
    """Query-to-query correlation of the attention distribution, averaged over cards."""
    n_q = attn.shape[1]
    cross = np.zeros((n_q, n_q))
    for c, b in enumerate(buckets):
        cross += np.corrcoef(card_attention(attn, c, len(b)))
    return cross / len(buckets)


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    join = pl.load_frame(paths, text=True)
    sample = stratified_sample(join)
    runner = pl.EncoderRunner(*paths.encoder())
    cards = tokenised_cards(join, sample, runner)
    print(f"cards={len(cards.texts)} dropped={cards.dropped}", flush=True)

    attn, pooled = pool_attention(runner, cards.texts)
    cached = pl.load_embedding_matrix(cards.names, join)
    print("replay vs cache max|d| =", float(np.abs(pooled - cached).max()), flush=True)

    stats = AttentionStats(attn.shape[1])
    for c, (text, b) in enumerate(zip(cards.texts, cards.buckets)):
        stats.add(card_attention(attn, c, len(b)), b, runner.tokenizer.tokenize(text),
                  {"name": cards.names[c], "kind": cards.kinds[c]})

    n = len(cards.texts)
    share = stats.bucket_share(n)
    share.to_csv(paths.out_dir / "q2_bucket_share.csv", index=False)
    ent_tab = stats.entropy_table()
    ent_tab.to_csv(paths.out_dir / "q2_entropy.csv", index=False)
    stats.top_tokens().to_csv(paths.out_dir / "q2_top_tokens.csv", index=False)
    cross = query_correlation(attn, cards.buckets)
    pd.DataFrame(cross).to_csv(paths.out_dir / "q2_query_corr.csv", index=False)
    pd.DataFrame(stats.per_card_rows).to_csv(paths.out_dir / "q2_per_card.csv", index=False)

    offdiag = cross[np.triu_indices(stats.n_q, 1)]
    summary = {
        "n_cards": n,
        "mean_tokens": float(np.mean([len(b) for b in cards.buckets])),
        "query_attn_corr_offdiag_mean": float(offdiag.mean()),
        "query_attn_corr_offdiag_min": float(offdiag.min()),
        "replay_max_abs_diff": float(np.abs(pooled - cached).max()),
    }
    write_json(paths.out_dir / "q2_summary.json", summary)
    print(share.round(4).to_string(index=False))
    print(ent_tab.round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
