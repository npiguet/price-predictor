"""Sections b and c: the three-channel decomposition of each feature's score
effect (also written to ``l_channels.csv``), and the same channels within
the forge-best vs forge-best stratum."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from _lib.stats import weighted_mean as wmean

from l_analyze_parts.effects import FEATURES, channel_effects
from l_analyze_parts.report import CH, MIN_N, SD_SCORE_PLAY, Corpus, K, Report, f3

TERMS = ("w_term", "m_term", "d_term")
MIRROR_CHANNELS = ["w_fb", "m_fb", "d_fb", "score_fb"]
CORPUS_CHANNELS = ["w", "m", "d", "score_overall"]
MIN_RATIO_BASE = 1e-4  # |Δscore| below which the stratum/corpus ratio is not printed


@dataclass(frozen=True)
class Decomposition:
    """Per feature: its channel effects (by label), its table row and its
    ``l_channels.csv`` record."""

    effects: dict
    rows: list
    records: list


def feature_row(lab: str, e: dict, terms: dict, pred: float) -> list:
    (dw, sw), (dm, sm), (dd, sd) = e["w"], e["m"], e["d"]
    ds, ss = e["score_overall"]
    return [
        lab, e["n_feat"],
        f"{dw:+.4f} ({sw:.4f})",
        f"{dm:+.4f} ({sm:.4f})",
        f"{dd:+.4f} ({sd:.4f})",
        f"{ds:+.4f} ({ss:.4f})",
        f"{ds / SD_SCORE_PLAY:+.2f}σ",
        f"{terms['w_term']:+.4f}",
        f"{terms['m_term']:+.4f}",
        f"{terms['d_term']:+.4f}",
        f"{pred:+.4f}",
    ]


def decompose(corpus: Corpus) -> Decomposition:
    """Each feature's channel effects and their linearised score terms."""
    out = Decomposition({}, [], [])
    for lab, col, scope in FEATURES:
        e = out.effects[lab] = channel_effects(corpus.C, col, scope, CH)
        dw, dm, dd = e["w"][0], e["m"][0], e["d"][0]
        terms = {"w_term": 2 * corpus.mbar * dw, "m_term": (2 * corpus.wbar - 1) * dm,
                 "d_term": dd / 2}
        pred = sum(terms.values())
        out.rows.append(feature_row(lab, e, terms, pred))
        out.records.append({"feature": lab, "n_cards": e["n_feat"],
                            **{f"d_{ch}": e[ch][0] for ch in CH},
                            **{f"se_{ch}": e[ch][1] for ch in CH},
                            **terms, "sum_terms": pred})
    return out


def say_intro(rep: Report, wbar: float) -> None:
    rep.say("## b. Three-channel decomposition (selection w / castability m / "
            "contribution d)")
    rep.say()
    rep.say(f"`score = m·(2w−1) + d/2`. Corpus mean w̄ = {wbar:.4f}, so at the margin "
            f"the `m` channel enters with weight 2w̄−1 = {2 * wbar - 1:+.4f}: linearised, "
            "`Δscore ≈ 2·m̄·Δw + (2w̄−1)·Δm + Δd/2`. Coefficients are WLS "
            f"(weights `n/(n+{K:g})`, cards with n_in_deck ≥ {MIN_N}), controlling for "
            "MV, MV² and creature-ness unless the feature *is* that control. "
            "HC0 SEs in parentheses.")
    rep.say()


def say_terms(rep: Report, dec: Decomposition, wbar: float) -> None:
    dm_morph = dec.effects["morph"]["m"][0]
    largest = {t: max(dec.records, key=lambda r, t=t: abs(r[t])) for t in TERMS}
    rep.say("The last four columns are the linearised attribution of Δscore to each "
            "channel; they reconstruct Δscore up to the interaction term. With "
            f"2w̄−1 = {2 * wbar - 1:+.4f}, morph's castability change "
            f"(Δm = {dm_morph:+.4f}) moves score by {(2 * wbar - 1) * dm_morph:+.4f}. "
            "Largest |term| over the features: "
            + "; ".join(f"{t[0]} {abs(r[t]):.4f} ({r['feature']})" for t, r in largest.items())
            + ".")
    rep.say()


def say_unadjusted(rep: Report, effects: dict) -> None:
    rep.say("Unadjusted differences (no MV/type control), for reference:")
    rows = []
    for lab, _, _ in FEATURES:
        e = effects[lab]
        rows.append([lab, f3(e["w_raw"]), f3(e["m_raw"]), f3(e["d_raw"]),
                     f3(e["score_overall_raw"]),
                     f"{e['score_overall_raw'] / SD_SCORE_PLAY:+.2f}σ"])
    rep.table(rows, ["feature", "Δw raw", "Δm raw", "Δd raw", "Δscore raw", "σ"])


def channels(rep: Report, corpus: Corpus, out_csv: Path) -> None:
    """(b) the three-channel decomposition; also written to ``l_channels.csv``."""
    say_intro(rep, corpus.wbar)
    dec = decompose(corpus)
    rep.table(dec.rows, ["feature", "n cards", "Δw (selection)", "Δm (castability)",
                         "Δd (contribution)", "Δscore_overall", "Δscore in σ",
                         "w term 2m̄·Δw", "m term (2w̄−1)·Δm", "d term Δd/2",
                         "Σ terms ≈ Δscore"])
    pd.DataFrame(dec.records).to_csv(out_csv, index=False)
    say_terms(rep, dec, corpus.wbar)
    say_unadjusted(rep, dec.effects)


def say_mirror_sizes(rep: Report, df: pd.DataFrame) -> None:
    rep.say(f"Stratum sizes: forge-best vs forge-best = "
            f"{int(df.fb_wins_in_deck.sum() + df.fb_losses_in_deck.sum()):,} "
            f"card-observations across "
            f"{int((df.n_fb >= MIN_N).sum()):,} cards with n ≥ {MIN_N}; "
            f"'same forge method vs itself' = "
            f"{int(df.ff_wins_in_deck.sum() + df.ff_losses_in_deck.sum()):,} "
            f"observations, {int((df.n_ff >= MIN_N).sum()):,} cards.")


def mirror_row(lab: str, e_st: dict, e_co: dict) -> list:
    """One feature's corpus → stratum change, fitted on the same cards."""
    ds_st = e_st["score_fb"][0]
    ds_co = e_co["score_overall"][0]
    return [
        lab, e_st["n_feat"],
        f"{e_co['w'][0]:+.4f} → {e_st['w_fb'][0]:+.4f}",
        f"{e_co['m'][0]:+.4f} → {e_st['m_fb'][0]:+.4f}",
        f"{e_co['d'][0]:+.4f} → {e_st['d_fb'][0]:+.4f}",
        f"{ds_co:+.4f} → {ds_st:+.4f} ({ds_st:.4f}±{e_st['score_fb'][1]:.4f})",
        f"{ds_st / ds_co:.2f}" if abs(ds_co) > MIN_RATIO_BASE else "—",
    ]


def forge_mirror(rep: Report, corpus: Corpus) -> None:
    """(c) the channels within the forge-best vs forge-best stratum."""
    df, C = corpus.df, corpus.C
    rep.say("## c. Within the forge-best vs forge-best stratum")
    rep.say()
    say_mirror_sizes(rep, df)
    S = df[(df.n_fb >= MIN_N)].copy()
    S["wt"] = S.n_fb / (S.n_fb + K)
    rep.say(f"Stratum win rate check: mean w in stratum = "
            f"{wmean(S.w_fb, S.wt):.4f} (symmetric matchup ⇒ 0.5), "
            f"corpus = {wmean(C.w, C.wt):.4f}.")
    rep.say()
    # corpus effects restricted to the same card subset, for a like-for-like ratio
    S2 = S.copy()
    S2["wt"] = S2.n_in_deck / (S2.n_in_deck + K)
    rows = [mirror_row(lab, channel_effects(S, col, scope, MIRROR_CHANNELS),
                       channel_effects(S2, col, scope, CORPUS_CHANNELS))
            for lab, col, scope in FEATURES]
    rep.table(rows, ["feature", "n cards", "Δw corpus → stratum",
                     "Δm corpus → stratum", "Δd corpus → stratum",
                     "Δscore corpus → stratum", "ratio"])
    rep.say("Both columns are fitted on the *same* card subset (cards with ≥ "
            f"{MIN_N} forge-best-mirror observations), so the change is the stratum, "
            "not the sample.")
    rep.say()
