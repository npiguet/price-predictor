"""T2 analysis: what card properties explain the scorer's marginal card value?

Reads t2_card_values.csv (produced by t2_marginal_values.py) and prints a
markdown report to stdout. OLS runs on standardized inputs so the coefficients
are directly comparable; the t-stats come from the classic sigma^2 (X'X)^-1
formula.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib import stats
from _lib.markdown import md_table

RARITIES = ["common", "uncommon", "rare", "mythic"]
MV_BUCKETS = [("0-1", 0, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4),
              ("5", 5, 5), ("6+", 6, 99)]


def fmt(v, nd=4):
    if v is None:
        return "--"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(f):
        return "--"
    return f"{f:+.{nd}f}" if abs(f) < 1e6 else f"{f:.3g}"


def ols_standardized(X, y, names):
    """OLS on z-scored X and y. Returns dict with betas, t-stats, R^2."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X, y = X[ok], y[ok]
    n = len(y)
    if n < len(names) + 5:
        return None

    sd = X.std(axis=0)
    keep = sd > 1e-12
    dropped = [nm for nm, k in zip(names, keep) if not k]
    Xk = X[:, keep]
    kept = [nm for nm, k in zip(names, keep) if k]
    Z = (Xk - Xk.mean(axis=0)) / Xk.std(axis=0)
    ysd = y.std()
    if ysd == 0:
        return None
    yz = (y - y.mean()) / ysd

    fit = stats.ols(np.column_stack([np.ones(n), Z]), yz)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(fit.se > 0, fit.beta / fit.se, np.nan)
    return {"names": ["const"] + kept, "beta": fit.beta, "t": t, "r2": fit.r2,
            "n": n, "dropped": dropped, "y_sd": float(ysd)}


def print_ols(title, res):
    print(f"\n**{title}**\n")
    if res is None:
        print("_too few usable rows to fit._")
        return
    print(f"N = {res['n']}, R^2 = {res['r2']:.4f}, sd(y) = {res['y_sd']:.4f}"
          + (f", dropped (no variance): {', '.join(res['dropped'])}" if res["dropped"] else ""))
    print()
    rows = []
    order = np.argsort(-np.abs(np.nan_to_num(res["t"])))
    for i in order:
        if res["names"][i] == "const":
            continue
        rows.append([res["names"][i], fmt(res["beta"][i], 4), fmt(res["t"][i], 1)])
    print(md_table(["term", "beta (std)", "t"], rows))


def group_stats(df, col, mask, label):
    s = pd.to_numeric(df.loc[mask, col], errors="coerce").dropna()
    if len(s) == 0:
        return [label, 0, "--", "--"]
    se = s.std() / np.sqrt(len(s)) if len(s) > 1 else np.nan
    return [label, len(s), fmt(s.mean()), fmt(se)]


NUMERIC = ["v_swap", "v_loo_rel", "v_loo_raw", "mean_deck_score", "mv", "colors",
           "power", "toughness", "det_power", "det_toughness", "combat_kw_count",
           "shrunk_play_score", "shrunk_draw_score", "shrunk_played_rate",
           "shrunk_cast_lift", "n_obs", "n_loo_contexts", "n_swap_contexts",
           "release_year", "printings_count"]
FLAGS = ["is_creature", "is_instant", "is_sorcery", "is_artifact", "is_enchantment",
         "is_planeswalker", "is_aura", "is_equipment", "has_evasion", "has_flying",
         "is_removal", "draws_cards", "vanilla"]
ZERO_FILLED = FLAGS + ["combat_kw_count", "n_loo_contexts", "n_swap_contexts"]


def numeric(df: pd.DataFrame, col) -> pd.Series:
    return pd.to_numeric(df.get(col), errors="coerce")


def read_rows(path: Path) -> pd.DataFrame:
    """The rows with a v_swap value; exits on a file without the column."""
    df = pd.read_csv(path)
    n_raw = len(df)
    if "v_swap" not in df.columns:
        sys.exit(f"{path} has no v_swap column -- wrong input file?")
    keep = numeric(df, "v_swap").notna()
    loo_only = int((~keep & numeric(df, "v_loo_rel").notna()).sum())
    df = df[keep].copy()
    print(f"_loaded {n_raw} rows; {len(df)} with a usable v_swap; {loo_only} further rows "
          f"carry only a LOO value (lands and 3+ colour cards have no eligible "
          f"two-colour swap context) and are dropped._\n")
    return df


def coerce(df: pd.DataFrame) -> None:
    """Every numeric and flag column as numbers (a missing one all NaN), the
    flags and counts NaN-free."""
    for c in NUMERIC + FLAGS:
        df[c] = numeric(df, c) if c in df.columns else np.nan
    for c in ZERO_FILLED:
        df[c] = df[c].fillna(0.0)


def mv_bucket(mv: float) -> str:
    return next((lab for lab, lo, hi in MV_BUCKETS if lo <= mv <= hi), "6+")


def derive(df: pd.DataFrame) -> None:
    """The regression terms and the grouping columns."""
    # power/toughness: text value, falling back to the deterministic block, then 0
    for c, d in (("power", "det_power"), ("toughness", "det_toughness")):
        df[c] = df[c].fillna(df[d]).fillna(0.0)
    df["n_colors"] = df["colors"].fillna(0.0)
    df["mv"] = df["mv"].fillna(0.0)
    df["mv2"] = df["mv"] ** 2
    df["evasion_nonflying"] = ((df["has_evasion"] > 0.5) & (df["has_flying"] < 0.5)).astype(float)
    df["pt_per_mv"] = (df["power"] + df["toughness"]) / np.maximum(df["mv"], 1.0)
    df["rarity"] = df.get("rarity", pd.Series([""] * len(df))).fillna("").astype(str)
    for r in RARITIES[1:]:
        df[f"rar_{r}"] = (df["rarity"] == r).astype(float)
    df["rar_unknown"] = (~df["rarity"].isin(RARITIES)).astype(float)
    df["mv_bucket"] = df["mv"].map(mv_bucket)
    df["category"] = np.select(
        [df["is_creature"] > 0.5, df["is_removal"] > 0.5, df["draws_cards"] > 0.5],
        ["creature", "removal", "card draw"], default="other noncreature")


def prepare(path: Path) -> pd.DataFrame:
    df = read_rows(path)
    coerce(df)
    derive(df)
    return df


CORR_VARS = [
    ("shrunk_play_score", "empirical play_score label"),
    ("shrunk_draw_score", "empirical draw_score label"),
    ("shrunk_played_rate", "empirical played_rate label"),
    ("shrunk_cast_lift", "empirical cast_lift label"),
    ("mv", "mana value"),
    ("power", "power"),
    ("toughness", "toughness"),
    ("pt_per_mv", "(P+T)/max(mv,1)  [creatures only]"),
]


def section_correlations(df):
    print("\n## 1. Correlations of the two marginal-value measures\n")
    both = df[df["v_loo_rel"].notna()]
    r, n = stats.pearson_n(both["v_swap"], both["v_loo_rel"])
    rho = stats.spearman(both["v_swap"], both["v_loo_rel"])
    print(f"Agreement between the measures: pearson r = {fmt(r)}, "
          f"spearman rho = {fmt(rho)} (n = {n}).\n")

    rows = []
    for col, label in CORR_VARS:
        if col not in df.columns:
            continue
        sub = df[df["is_creature"] > 0.5] if col == "pt_per_mv" else df
        cells = [label]
        for target in ("v_swap", "v_loo_rel"):
            r, n = stats.pearson_n(sub[target], sub[col])
            rho = stats.spearman(sub[target], sub[col])
            cells += [fmt(r, 3), fmt(rho, 3), n]
        rows.append(cells)
    print(md_table(
        ["vs", "r(v_swap)", "rho(v_swap)", "n", "r(v_loo_rel)", "rho(v_loo_rel)", "n"],
        rows))


OLS_TERMS = ["mv", "mv2", "is_creature", "has_flying", "evasion_nonflying",
             "combat_kw_count", "is_removal", "draws_cards", "vanilla", "is_aura",
             "is_equipment", "is_instant", "is_sorcery", "power", "toughness",
             "n_colors", "rar_uncommon", "rar_rare", "rar_mythic", "rar_unknown"]


def fit(df: pd.DataFrame, terms: list[str]):
    return ols_standardized(df[terms].to_numpy(float), df["v_swap"].to_numpy(float), terms)


def models_agree(res_a, res_a2) -> bool:
    """Whether model A' fits the same rows as model A (every row is labelled)."""
    return res_a is not None and res_a2 is not None and res_a["n"] == res_a2["n"]


def shrink_cell(a: float, b: float) -> str:
    """How much of ``a``'s size ``b`` loses, as a signed percentage."""
    shrink = 1 - abs(b) / abs(a) if abs(a) > 1e-9 else np.nan
    return "--" if not np.isfinite(shrink) else f"{100 * shrink:+.0f}%"


def print_shrinkage(res_a2, res_b, terms: list[str]) -> None:
    """Model B's gain in R^2 over A', and each term's coefficient in both."""
    print(f"\n**delta R^2 from adding shrunk_play_score: "
          f"{res_b['r2'] - res_a2['r2']:+.4f}** "
          f"({res_a2['r2']:.4f} -> {res_b['r2']:.4f}, N = {res_b['n']})\n")
    ba = dict(zip(res_a2["names"], res_a2["beta"]))
    bb = dict(zip(res_b["names"], res_b["beta"]))
    rows = [[t, fmt(ba[t]), fmt(bb[t]), shrink_cell(ba[t], bb[t])]
            for t in terms if t in ba and t in bb]
    rows.sort(key=lambda r: -abs(float(r[1])) if r[1] != "--" else 0)
    print("Does the label eat the flags' coefficients?\n")
    print(md_table(["term", "beta A'", "beta B", "shrinkage"], rows))


def section_ols(df):
    print("\n\n## 2. OLS on v_swap (standardized coefficients)\n")
    terms = [t for t in OLS_TERMS if t in df.columns]
    res_a = fit(df, terms)
    print_ols("Model A -- card properties only", res_a)

    sub = df[df["shrunk_play_score"].notna()]
    if len(sub) < len(terms) + 10:
        print("\n_too few rows with a play_score label for model B._")
        return
    res_a2 = fit(sub, terms)
    res_b = fit(sub, terms + ["shrunk_play_score"])
    if models_agree(res_a, res_a2):
        print("\n**Model A' -- same terms, restricted to rows with a play_score label**\n")
        print("_identical to model A: every scored card carries an empirical label._")
    else:
        print_ols("Model A' -- same terms, restricted to rows with a play_score label",
                  res_a2)
    print_ols("Model B -- A' + empirical shrunk_play_score", res_b)
    if res_a2 and res_b:
        print_shrinkage(res_a2, res_b, terms)


def section_groups(df):
    print("\n\n## 3. Group means of v_swap\n")

    print("### by rarity\n")
    rows = [group_stats(df, "v_swap", df["rarity"] == r, r) for r in RARITIES]
    rows.append(group_stats(df, "v_swap", ~df["rarity"].isin(RARITIES), "unknown"))
    print(md_table(["rarity", "n", "mean v_swap", "se"], rows))

    print("\n### by mana value\n")
    rows = [group_stats(df, "v_swap", df["mv_bucket"] == lab, f"MV {lab}")
            for lab, _lo, _hi in MV_BUCKETS]
    print(md_table(["mv bucket", "n", "mean v_swap", "se"], rows))

    print("\n### by card category\n")
    rows = [group_stats(df, "v_swap", df["category"] == c, c)
            for c in ("creature", "removal", "card draw", "other noncreature")]
    print(md_table(["category", "n", "mean v_swap", "se"], rows))

    print("\n### vanilla vs keyworded creatures\n")
    cre = df["is_creature"] > 0.5
    rows = [
        group_stats(df, "v_swap", cre & (df["vanilla"] > 0.5), "vanilla creature"),
        group_stats(df, "v_swap", cre & (df["vanilla"] < 0.5) & (df["combat_kw_count"] > 0),
                    "creature w/ combat kw"),
        group_stats(df, "v_swap", cre & (df["vanilla"] < 0.5) & (df["combat_kw_count"] == 0),
                    "creature, no combat kw (text only)"),
    ]
    print(md_table(["group", "n", "mean v_swap", "se"], rows))

    print("\n### flying vs ground creatures, matched by MV bucket\n")
    rows = []
    for lab, _lo, _hi in MV_BUCKETS:
        cell = cre & (df["mv_bucket"] == lab)
        f = group_stats(df, "v_swap", cell & (df["has_flying"] > 0.5), lab)
        g = group_stats(df, "v_swap", cell & (df["has_flying"] < 0.5), lab)
        try:
            diff = fmt(float(f[2]) - float(g[2]))
        except ValueError:
            diff = "--"
        rows.append([lab, f[1], f[2], g[1], g[2], diff])
    print(md_table(["mv bucket", "n flying", "mean (flying)", "n ground",
                    "mean (ground)", "flying - ground"], rows))


def section_extremes(df, k):
    print(f"\n\n## 4. Extremes: top/bottom {k} cards by v_swap\n")
    cols = ["name", "v_swap", "n_swap_contexts", "mv", "rarity",
            "shrunk_play_score", "category"]
    cols = [c for c in cols if c in df.columns]
    d = df.sort_values("v_swap", ascending=False)

    def block(sub, title):
        print(f"### {title}\n")
        rows = []
        for _i, r in sub.iterrows():
            ctx = r.get("n_swap_contexts")
            ctx = int(ctx) if pd.notna(ctx) else 0
            rows.append([r["name"], fmt(r["v_swap"]), ctx,
                         fmt(r.get("mv"), 1), r.get("rarity", "") or "--",
                         fmt(r.get("shrunk_play_score"), 4), r.get("category", "")])
        print(md_table(["name", "v_swap", "ctx", "mv", "rarity", "play_score", "category"],
                       rows))

    block(d.head(k), f"top {k}")
    print()
    block(d.tail(k).iloc[::-1], f"bottom {k}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, required=True,
                    help="t2_card_values.csv, written by t2_marginal_values.py.")
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args()

    if not args.csv.exists():
        sys.exit(f"missing input: {args.csv}")

    print("# T2 -- marginal card value under the scorer\n")
    print(f"_source: `{args.csv.name}`_\n")
    df = prepare(args.csv)
    if len(df) < 10:
        print("**Too few rows with v_swap for a meaningful report.**")
        return

    has_loo = df["n_loo_contexts"] > 0
    med_loo = df.loc[has_loo, "n_loo_contexts"].median() if has_loo.any() else np.nan
    print("Coverage (rows with a v_swap value): "
          f"{int(has_loo.sum())} of them also have LOO contexts "
          f"(median {med_loo:.0f} contexts each), "
          f"{len(df)} have swap-in values "
          f"(median {df['n_swap_contexts'].median():.0f} contexts). "
          f"sd(v_swap) = {df['v_swap'].std():.4f}, "
          f"sd(v_loo_rel) = {df['v_loo_rel'].std():.4f}.")

    section_correlations(df)
    section_ols(df)
    section_groups(df)
    section_extremes(df, min(args.top, len(df)))


if __name__ == "__main__":
    main()
