"""C10 — the price of a mana: cost sweeps at fixed effect, on both heads.

Every battery holds a card's text fixed and rewrites only a cost, so the
predicted change is the encoder's price for the mana itself. All edits are
within-line token substitutions (the clean, mean-zero null family from R1c);
readouts are the fidelity probes' ``score_play`` (winnability) and
``played_rate`` (the castability/agency head), both in label-SD units.

(i)   Mana-cost sweep: rewrite the generic component of the mana cost to
      k = 0..8, keeping colored pips, on three classes — vanilla creatures,
      creatures with rules text, and noncreature spells. Written both as
      absolute curves (mean prediction at each k) and as same-card deltas
      aligned on the card's real cost.
(ii)  Activation-cost sweep: creatures whose first activated ability costs
      mana (with or without {T}); rewrite the generic component to k = 0..6.
      Mana abilities ("add {…}") are excluded.
(iii) The {T} contrasts: drop ", {T}" from a mana-plus-tap activation cost,
      add ", {T}" to a mana-only one, and replace a bare {T} cost with {1}.
(iv)  Label-side check: families of real cards whose converted text is
      identical except for name and mana cost. Within-family WLS of the
      labels on mana value gives the corpus's own price per mana.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from _lib.stats import Resample, bootstrap_ci, wls  # noqa: E402

SEED = 11
ACT_COST_RE = re.compile(
    r"^(?:\{(\d+)\})?((?:\{[WUBRG]\})*)(, \{T\})?$|^(\{T\})$")
SWEEP_K = list(range(0, 9))
ACT_K = list(range(0, 7))


def parse_activated(stripped: str) -> tuple[int, str, str] | None:
    """(line index, cost part, effect) of the first activated ability."""
    ls = cc.lines(stripped)
    i = cc.find_line(ls, "activated[1]:")
    if i < 0:
        return None
    parts = ls[i].split(": ", 2)
    if len(parts) != 3:
        return None
    return i, parts[1], parts[2]


def parse_act_cost(cost: str) -> tuple[int, str, bool] | None:
    """(generic, pips, has_tap) for a mana / mana+{T} / bare-{T} cost."""
    m = ACT_COST_RE.match(cost)
    if not m:
        return None
    if m.group(4):  # bare {T}
        return 0, "", True
    if not m.group(1) and not m.group(2):
        return None  # empty mana part without bare-{T} form
    return int(m.group(1) or 0), m.group(2) or "", bool(m.group(3))


def fmt_act_cost(k: int, pips: str, tap: bool) -> str:
    mana = "" if (k == 0 and not pips) else cc.fmt_cost(k, pips)
    if tap:
        return f"{mana}, {{T}}" if mana else "{T}"
    return mana if mana else "{0}"


def set_act_cost(stripped: str, line_i: int, cost: str, effect: str) -> str:
    return cc.replace_in_line(stripped, line_i, f"activated[1]: {cost}: {effect}")


def head_ci(values: np.ndarray, lo_key: str, hi_key: str) -> dict:
    lo, hi = bootstrap_ci(values, Resample(seed=7))
    return {lo_key: lo, hi_key: hi}


def curve_rows(cls: str, ks, S: pl.Scored) -> list[dict]:
    return [{
        "class": cls, "k": k, "n": S.sp.shape[0],
        "score_play_sd": float(S.sp[:, i].mean()), **head_ci(S.sp[:, i], "sp_ci_lo", "sp_ci_hi"),
        "played_rate_sd": float(S.pr[:, i].mean()), **head_ci(S.pr[:, i], "pr_ci_lo", "pr_ci_hi"),
        "off_manifold": float(S.off[:, i].mean()),
    } for i, k in enumerate(ks)]


def delta_rows(cls: str, ks, S: pl.Scored, g_real: np.ndarray) -> list[dict]:
    """Same-card deltas aligned on the real generic cost."""
    rows = []
    k_arr = np.asarray(ks)
    in_range = (g_real >= k_arr.min()) & (g_real <= k_arr.max())
    for dlt in range(-2, 5):
        target = g_real + dlt
        ok = in_range & (target >= k_arr.min()) & (target <= k_arr.max())
        if ok.sum() < 15:
            continue
        col_t = np.searchsorted(k_arr, target[ok])
        col_0 = np.searchsorted(k_arr, g_real[ok])
        r = np.arange(len(g_real))[ok]
        ds = S.sp[r, col_t] - S.sp[r, col_0]
        dp = S.pr[r, col_t] - S.pr[r, col_0]
        rows.append({
            "class": cls, "delta_mana": dlt, "n": int(ok.sum()),
            "d_score_play_sd": float(ds.mean()), **head_ci(ds, "ds_ci_lo", "ds_ci_hi"),
            "d_played_rate_sd": float(dp.mean()), **head_ci(dp, "dp_ci_lo", "dp_ci_hi"),
        })
    return rows


def family_slope(sub: pd.DataFrame, group_cols: list[str]) -> list[dict]:
    """Within-family WLS slope of each head on mana value.

    Families are groups identical on ``group_cols``; keep only groups
    where mana value actually varies, demean with the WLS weights so
    the slope is a pure within-family contrast, and fit without an
    intercept on the demeaned columns.
    """
    varies = sub.groupby(group_cols, dropna=False)["mv"].transform("nunique")
    sub = sub[varies >= 2]
    if len(sub) < 10:
        return []
    g = sub.groupby(group_cols, dropna=False)
    wsum = g["w"].transform("sum")

    def wdemean(col: str) -> np.ndarray:
        wm = (sub[col] * sub["w"]).groupby(
            [sub[c] for c in group_cols], dropna=False).transform("sum") / wsum
        return (sub[col] - wm).to_numpy()

    x = wdemean("mv")[:, None]
    rows = []
    for head, col in (("score_play", "sp"), ("played_rate", "pr")):
        fit = wls(x, wdemean(col), sub["w"].to_numpy())
        rows.append({
            "head": head, "n_families": int(g.ngroups), "n_cards": len(sub),
            "slope_sd_per_mana": float(fit.beta[0]), "se": float(fit.se[0]),
        })
    return rows


@dataclass(frozen=True)
class Pick:
    """How a sweep samples its base cards: the cap and the progress line's names."""

    cap: int
    tag: str
    label: str


def _sample(mask: np.ndarray, pick: Pick, rng: np.random.Generator) -> np.ndarray:
    idx = cc.sample_rows(mask, pick.cap, rng)
    print(f"[{pick.tag}] {pick.label}: {len(idx)} of {int(mask.sum())} eligible", flush=True)
    return idx


@dataclass(frozen=True)
class ActivatedAbilities:
    """The first activated ability of every card: its parse, its parsed cost,
    and whether it is a costed non-mana ability the sweeps may rewrite."""

    parsed: list
    cost: list
    ok: np.ndarray

    @classmethod
    def of(cls, stripped: list[str]) -> ActivatedAbilities:
        act = [parse_activated(s) for s in stripped]
        cost = [parse_act_cost(a[1]) if a else None for a in act]
        is_mana_ability = np.array([bool(a) and "add {" in a[2] for a in act])
        ok = np.array([a is not None for a in cost]) & ~is_mana_ability
        return cls(act, cost, ok)

    def mask(self, test) -> np.ndarray:
        """Cards whose parsed cost satisfies ``test`` (None counts as no)."""
        return np.array([bool(a) and test(a) for a in self.cost], dtype=bool)

    def texts(self, stripped: list[str], rows: np.ndarray, arms) -> list[str]:
        """Per row, one text per cost ``arms(generic, pips, tap)`` gives."""
        texts = []
        for r in rows:
            line_i, _, effect = self.parsed[r]
            generic, pips, tap = self.cost[r]
            texts += [set_act_cost(stripped[r], line_i, c, effect)
                      for c in arms(generic, pips, tap)]
        return texts


def _cost_classes(C: cc.CardCorpus) -> dict[str, np.ndarray]:
    types = [cc.get_field(s, "types:") or "" for s in C.text]
    is_spell = np.array([("instant" in t or "sorcery" in t) for t in types])
    has_cost = np.array([p is not None for p in C.parsed_cost])
    return {
        "vanilla creature": has_cost & C.is_creature & (C.n_abilities == 0),
        "creature with text": has_cost & C.is_creature & (C.n_abilities > 0),
        "noncreature spell": has_cost & is_spell,
    }


def _cost_sweep(paths: pl.EncoderPaths, C: cc.CardCorpus, rng: np.random.Generator) -> None:
    """(i) mana-cost sweep."""
    stripped, parsed = C.text, C.parsed_cost
    curves, deltas = [], []
    for cls, mask in _cost_classes(C).items():
        idx = _sample(mask, Pick(150, "sweep", cls), rng)
        S = pl.score_texts(paths, [cc.set_cost(stripped[r], cc.fmt_cost(k, parsed[r][1]))
                            for r in idx for k in SWEEP_K]).reshape(len(idx), len(SWEEP_K))
        curves += curve_rows(cls, SWEEP_K, S)
        deltas += delta_rows(cls, SWEEP_K, S, np.array([parsed[r][0] for r in idx]))
    pl.write_table(curves, paths.out_dir / "c10_cost_curves.csv")
    pl.write_table(deltas, paths.out_dir / "c10_cost_deltas.csv")


def _activation_groups(C: cc.CardCorpus, acts: ActivatedAbilities) -> dict[str, np.ndarray]:
    ok_crea = acts.ok & C.is_creature
    return {
        "activation mana + {T}": ok_crea & acts.mask(lambda a: a[2]),
        "activation mana only": ok_crea & acts.mask(lambda a: not a[2]),
    }


def _activation_sweep(paths: pl.EncoderPaths, C: cc.CardCorpus, acts: ActivatedAbilities,
                      rng: np.random.Generator) -> None:
    """(ii) activation-cost sweep on creatures."""
    curves, deltas = [], []
    for cls, mask in _activation_groups(C, acts).items():
        idx = _sample(mask, Pick(150, "activation", cls), rng)
        texts = acts.texts(C.text, idx, lambda _g, pips, tap: [
            fmt_act_cost(k, pips, tap) for k in ACT_K])
        S = pl.score_texts(paths, texts).reshape(len(idx), len(ACT_K))
        curves += curve_rows(cls, ACT_K, S)
        deltas += delta_rows(cls, ACT_K, S, np.array([acts.cost[r][0] for r in idx]))
    pl.write_table(curves, paths.out_dir / "c10_ability_curves.csv")
    pl.write_table(deltas, paths.out_dir / "c10_ability_deltas.csv")


def _drop_tap_arms(g: int, pips: str, _tap: bool) -> tuple[str, str]:
    return fmt_act_cost(g, pips, True), fmt_act_cost(g, pips, False)


def _add_tap_arms(g: int, pips: str, _tap: bool) -> tuple[str, str]:
    return fmt_act_cost(g, pips, False), fmt_act_cost(g, pips, True)


def _bare_tap_arms(_g: int, _pips: str, _tap: bool) -> tuple[str, str]:
    return "{T}", "{1}"


def _tap_contrasts(paths: pl.EncoderPaths, C: cc.CardCorpus, acts: ActivatedAbilities,
                   rng: np.random.Generator) -> None:
    """(iii) the {T} contrasts."""
    groups = _activation_groups(C, acts)
    specs = [
        ("drop {T} from mana+{T} cost", groups["activation mana + {T}"]
         & acts.mask(lambda a: a[0] > 0 or a[1]), _drop_tap_arms),
        ("add {T} to mana-only cost", groups["activation mana only"], _add_tap_arms),
        ("bare {T} cost -> {1}", acts.ok & C.is_creature
         & np.array([a == (0, "", True) for a in acts.cost], dtype=bool), _bare_tap_arms),
    ]
    tap_rows = []
    for label, mask, arms in specs:
        idx = _sample(mask, Pick(400, "tap", label), rng)
        S = pl.score_texts(paths, acts.texts(C.text, idx, arms)).reshape(len(idx), 2)
        for head, M in (("score_play", S.sp), ("played_rate", S.pr)):
            tap_rows.append(pl.contrast_row(
                pl.ArmDelta(M[:, 1] - M[:, 0], off=S.off),
                lead={"contrast": label, "head": head}))
    pl.write_table(tap_rows, paths.out_dir / "c10_tap_contrasts.csv")


def _label_families(paths: pl.EncoderPaths, j: pd.DataFrame, C: cc.CardCorpus) -> None:
    """(iv) label-side same-text families."""
    parsed = C.parsed_cost
    key = ["\n".join(ln for ln in cc.lines(s) if not ln.startswith("mana cost:"))
           for s in C.text]
    fam = pd.DataFrame({
        "key": key,
        "mv": [(p[0] + p[1].count("{")) if p else np.nan for p in parsed],
        "is_crea": C.is_creature,
        "generic": [p[0] if p else np.nan for p in parsed],
        "pips": [p[1] if p else None for p in parsed],
        "sp": j["shrunk_score_play"].to_numpy(float) / pl.SD["score_play"],
        "pr": j["shrunk_played_rate"].to_numpy(float) / pl.SD["played_rate"],
        "w": j["w_score_play"].to_numpy(float),
    })
    fam = fam[np.isfinite(fam["mv"]) & np.isfinite(fam["sp"]) & (fam["w"] > 0)].copy()
    fam_rows = []
    for label, sub, gcols in (
            ("all families", fam, ["key"]),
            ("creature families", fam[fam["is_crea"]], ["key"]),
            ("noncreature families", fam[~fam["is_crea"]], ["key"]),
            ("same pips, generic differs", fam, ["key", "pips"])):
        fam_rows += [{"families": label, **row} for row in family_slope(sub, gcols)]
    pl.write_table(fam_rows, paths.out_dir / "c10_label_families.csv")


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    j = pl.load_frame(paths, text=True)
    C = cc.CardCorpus.of(j)
    rng = np.random.default_rng(SEED)
    _cost_sweep(paths, C, rng)
    acts = ActivatedAbilities.of(C.text)
    _activation_sweep(paths, C, acts, rng)
    _tap_contrasts(paths, C, acts, rng)
    _label_families(paths, j, C)


if __name__ == "__main__":
    sys.exit(main())
