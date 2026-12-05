"""T6 P2, SAB over-smoothing and PMA pooling: per deck, the mean pairwise
cosine of the card representations at each depth, and the PMA attention's
entropy, dispersion and mass on lands."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from _lib.markdown import banner, print_table
from _lib.markdown import num as fmt
from scorer_probes import probe_lib as pl
from scorer_probes.t6_mechanism_parts.common import Ctx, DeckSample


def mean_pairwise_cos(x: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Per-deck mean off-diagonal cosine similarity over non-padding rows."""
    xn = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    sim = xn @ xn.transpose(1, 2)
    m = mask.to(x.dtype)
    pair = m.unsqueeze(2) * m.unsqueeze(1)
    n = m.sum(1)
    total = (sim * pair).sum(dim=(1, 2)) - n           # drop the unit diagonal
    denom = (n * (n - 1)).clamp_min(1.0)
    out = (total / denom).float().cpu().numpy()
    return np.where(n.cpu().numpy() >= 2, out, np.nan)


def mean_norm(x: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    m = mask.to(x.dtype)
    nrm = (x.norm(dim=-1) * m).sum(1) / m.sum(1).clamp_min(1.0)
    return nrm.float().cpu().numpy()


class PmaWeightCapture:
    """Context manager: make ``pma.attn`` hand back its attention weights.

    ``PMA.forward`` calls ``self.attn(...)`` and discards the second return
    value, so a plain forward hook cannot see the weights. Instead we shadow
    the module's bound ``forward`` with a closure that forces
    ``need_weights=True, average_attn_weights=False`` and stashes the result.
    Instance-attribute assignment shadows the class method for
    ``nn.Module.__call__`` (which resolves ``self.forward``); ``__exit__``
    deletes it, restoring the original.

    Note: ``need_weights=True`` forces torch's non-fused attention path, so
    scores from a captured forward can differ from the fused path in the last
    couple of float digits. Only the weights are used from these runs.
    """

    def __init__(self, pma):
        self.pma = pma
        self.orig = None
        self.weights: torch.Tensor | None = None

    def __enter__(self):
        attn = self.pma.attn
        self.orig = attn.forward
        cap = self

        def wrapped(query, key, value, key_padding_mask=None, need_weights=True,
                    attn_mask=None, average_attn_weights=True, is_causal=False):
            out, w = cap.orig(query, key, value, key_padding_mask=key_padding_mask,
                              need_weights=True, attn_mask=attn_mask,
                              average_attn_weights=False, is_causal=is_causal)
            cap.weights = w.detach()
            return out, w

        attn.forward = wrapped
        return self

    def __exit__(self, *exc):
        del self.pma.attn.forward
        return False


class SabCapture:
    """Context manager: forward hooks keeping each SAB layer's latest output."""

    def __init__(self, layers):
        self.layers = layers
        self.outputs: dict[int, torch.Tensor] = {}
        self.handles = []

    def _hook(self, i: int):
        def hook(_module, _args, output):
            self.outputs[i] = output.detach()
        return hook

    def __enter__(self):
        self.handles = [sab.register_forward_hook(self._hook(i))
                        for i, sab in enumerate(self.layers)]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        return False

    def take(self) -> list[torch.Tensor]:
        """Every layer's output of the last forward pass, in depth order."""
        reps = [self.outputs[i] for i in range(len(self.layers))]
        self.outputs.clear()
        return reps


class LayerTally:
    """Per depth, each deck's mean pairwise cosine and mean L2 norm of its
    card representations."""

    def __init__(self, labels: list[str]):
        self.labels = labels
        self.cos: list[list[np.ndarray]] = [[] for _ in labels]
        self.norm: list[list[np.ndarray]] = [[] for _ in labels]

    def add(self, reps: list[torch.Tensor], mask: torch.Tensor) -> None:
        for j, rep in enumerate(reps):
            self.cos[j].append(mean_pairwise_cos(rep, mask))
            self.norm[j].append(mean_norm(rep, mask))

    def rows(self) -> list[dict]:
        cos = [np.concatenate(a) for a in self.cos]
        nrm = [np.concatenate(a) for a in self.norm]
        return [{"layer": lab, "cos_mean": float(np.nanmean(c)),
                 "cos_std": float(np.nanstd(c)), "cos_min": float(np.nanmin(c)),
                 "cos_max": float(np.nanmax(c)), "norm_mean": float(nn_.mean())}
                for lab, c, nn_ in zip(self.labels, cos, nrm)]


@dataclass(frozen=True)
class Attention:
    """Per deck: the PMA attention's normalized entropy, CV and max/uniform
    ratio (decks, heads, seeds), its per-seed mass on lands (decks, seeds),
    and the deck's nonbasic-land fraction."""

    entropy: np.ndarray
    cv: np.ndarray
    max_ratio: np.ndarray
    land: np.ndarray
    land_frac: np.ndarray

    @property
    def with_land(self) -> np.ndarray:
        return self.land_frac > 0

    def dispersion_row(self, s: int) -> dict:
        return {"seed": s, "one_minus_entropy": float(1.0 - self.entropy[:, :, s].mean()),
                "cv": float(self.cv[:, :, s].mean()),
                "max_over_uniform": float(self.max_ratio[:, :, s].mean())}

    def seed_land_row(self, s: int) -> dict:
        m_l = float(self.land[:, s].mean())
        with_land = self.with_land
        if not with_land.any():
            lift = land_decks = float("nan")
        else:
            lift = float(np.mean(self.land[with_land, s] / self.land_frac[with_land]))
            land_decks = float(self.land[with_land, s].mean())
        return {"seed": s, "land_mass": m_l, "nonland_mass": 1.0 - m_l,
                "land_lift": lift, "land_mass_land_decks": land_decks}


@dataclass
class AttentionTally:
    """The ``Attention`` arrays, one batch at a time."""

    entropy: list = field(default_factory=list)
    cv: list = field(default_factory=list)
    max_ratio: list = field(default_factory=list)
    land: list = field(default_factory=list)
    land_frac: list = field(default_factory=list)

    def add(self, w: torch.Tensor, cards: torch.Tensor, mask: torch.Tensor) -> None:
        """One batch's weights ``w`` (B, heads, seeds, L) over its padded cards."""
        m = mask.to(w.dtype)
        p = w * m[:, None, None, :]
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-12)
        ent = -(torch.where(p > 0, p * p.log(), torch.zeros_like(p))).sum(-1)
        n_cards = m.sum(1).clamp_min(2.0)
        self.entropy.append((ent / n_cards.log()[:, None, None]).float().cpu().numpy())
        # Normalized entropy saturates at ~1.0 for near-uniform attention
        # (H/log n = 1 - O(cv^2)), so also record two linear dispersion
        # measures against the uniform weight 1/n.
        uni = (1.0 / n_cards)[:, None, None]              # (B,1,1)
        var = (((p - uni[..., None]) ** 2) * m[:, None, None, :]).sum(-1) \
            / n_cards[:, None, None]
        self.cv.append((var.sqrt() / uni).float().cpu().numpy())
        self.max_ratio.append((p.max(-1).values / uni).float().cpu().numpy())
        # per-seed (head-averaged) attention mass on lands
        land = pl.land_mask(cards).to(w.dtype) * m
        ps = p.mean(1)                                   # (B, seeds, L)
        self.land.append((ps * land[:, None, :]).sum(-1).float().cpu().numpy())
        self.land_frac.append((land.sum(1) / m.sum(1)).float().cpu().numpy())

    def result(self) -> Attention:
        return Attention(np.concatenate(self.entropy), np.concatenate(self.cv),
                         np.concatenate(self.max_ratio), np.concatenate(self.land),
                         np.concatenate(self.land_frac))


def capture(ctx: Ctx, sample: DeckSample) -> tuple[LayerTally, Attention]:
    """Score the sample with every SAB output and the PMA weights captured."""
    model = ctx.model
    layers = LayerTally(["input(norm)"] + [f"sab{i + 1}" for i in range(len(model.sab_layers))])
    attention = AttentionTally()
    with SabCapture(model.sab_layers) as sab, PmaWeightCapture(model.pma) as pma:
        def per_batch(cards, mask):
            with torch.no_grad():
                layers.add([model.normalize_features(cards)] + sab.take(), mask)
                attention.add(pma.weights, cards, mask)

        ctx.score(ctx.mats(sample.decks), per_batch=per_batch)
    return layers, attention.result()


def print_layers(layer_rows: list[dict], d_model: int) -> None:
    print("\n### P2a -- mean pairwise cosine between card representations\n")
    print_table(["depth", "mean cos", "std", "min deck", "max deck", "mean L2 norm"],
                [[r["layer"], fmt(r["cos_mean"]), fmt(r["cos_std"]), fmt(r["cos_min"]),
                  fmt(r["cos_max"]), fmt(r["norm_mean"], 3)] for r in layer_rows])
    print("\n(cos -> 1.0 with depth = over-smoothing: every card ends up pointing "
          "the same way, so the pooled vector can only read the deck-level average. "
          f"Every SAB output is LayerNormed, so its norm is pinned near "
          f"sqrt(d_model) = {math.sqrt(d_model):.2f}.)")


def print_entropy(ent: np.ndarray) -> None:
    print("\n### P2b -- PMA attention entropy (normalized by log n_cards)\n")
    n_heads, n_seeds = ent.shape[1], ent.shape[2]
    print_table(["seed \\ head"] + [f"h{h}" for h in range(n_heads)] + ["seed mean"],
                [[f"seed{s}"] + [fmt(ent[:, h, s].mean(), 6) for h in range(n_heads)]
                 + [fmt(ent[:, :, s].mean(), 6)] for s in range(n_seeds)])
    print(f"\noverall mean normalized entropy = {fmt(ent.mean(), 6)} "
          f"(1.0 = uniform attention = plain mean pooling; "
          f"std over decks = {fmt(ent.mean(axis=(1, 2)).std(), 6)})")


def print_dispersion(disp_rows: list[dict]) -> None:
    print("\nNormalized entropy is quadratically flat near uniform "
          "(H/log n = 1 - O(cv^2)), so two linear dispersion measures:\n")
    print_table(["seed", "1 - norm. entropy", "attn CV (std / uniform weight)",
                 "max weight / uniform"],
                [[f"seed{r['seed']}", f"{r['one_minus_entropy']:.2e}", fmt(r["cv"]),
                  fmt(r["max_over_uniform"])] for r in disp_rows])
    print("\n(CV = 0 and max/uniform = 1 would be exactly-uniform attention; the "
          "PMA is then literally a mean-pooler over card representations.)")


def print_land(att: Attention, seed_rows: list[dict]) -> None:
    print("\n### P2c -- per-seed attention mass on lands vs nonland cards\n")
    landfrac = att.land_frac
    print(f"deck land fraction (nonbasic lands / nonbasic cards): "
          f"mean {fmt(landfrac.mean())}, max {fmt(landfrac.max())}; "
          f"{int(att.with_land.sum())}/{len(landfrac)} decks contain a nonbasic land")
    print()
    print_table(["seed", "mass on lands", "mass on nonland cards",
                 "land lift (mass/frac, land-holding decks)"],
                [[f"seed{r['seed']}", fmt(r["land_mass"]), fmt(r["nonland_mass"]),
                  fmt(r["land_lift"], 3)] for r in seed_rows])
    print("\n(lift = 1 means the seed spreads attention over lands exactly in "
          "proportion to their share of the deck; >> 1 would be a 'land seed'. "
          "Decks with no nonbasic land are excluded from the lift, where the "
          "ratio is 0/0.)")


def probe2(ctx: Ctx, sample: DeckSample) -> dict:
    banner("## P2 -- SAB over-smoothing and PMA pooling")
    layers, att = capture(ctx, sample)
    ent = att.entropy
    n_heads, n_seeds = ent.shape[1], ent.shape[2]

    layer_rows = layers.rows()
    print_layers(layer_rows, ctx.d_model)
    print_entropy(ent)
    disp_rows = [att.dispersion_row(s) for s in range(n_seeds)]
    print_dispersion(disp_rows)
    seed_rows = [att.seed_land_row(s) for s in range(n_seeds)]
    print_land(att, seed_rows)

    return {"layers": layer_rows,
            "entropy_mean": float(ent.mean()),
            "entropy_by_seed_head": ent.mean(axis=0).tolist(),
            "entropy_per_seed": ent.mean(axis=(0, 1)).tolist(),
            "attn_cv_mean": float(att.cv.mean()),
            "attn_max_over_uniform_mean": float(att.max_ratio.mean()),
            "dispersion_per_seed": disp_rows,
            "n_heads": n_heads, "n_seeds": n_seeds,
            "seed_land_mass": seed_rows,
            "deck_land_fraction_mean": float(att.land_frac.mean()),
            "n_decks_with_nonbasic_land": int(att.with_land.sum()),
            "n_decks": len(sample.decks)}
