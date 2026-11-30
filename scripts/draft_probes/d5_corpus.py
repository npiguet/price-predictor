"""D5 — three corpus-only probes of what the gen-4 margin actually is.

Everything here is arithmetic over the four gen-4 yardstick corpora (500 drafts
each, 8-seat pods, 3x15, argmax policy) and over the four gen-4 online-GRPO
training logs. No model is loaded; no GPU is touched.

A1 — the geometry the model cannot see
    The typed-token state a draft agent consumes carries no seat index and no
    pass direction: the policy literally cannot know who sits upstream of it.
    But the corpus records the seating exactly, so we can ask whether the gen-4
    margin nevertheless moves with it. If it does, the "advantage" is partly a
    property of where gen-4 seats landed in the pod rather than of how they
    pick. Outcome is the leave-one-out pod-relative ``deck_score`` the agent was
    actually trained on. The known confound is crowding — more strong seats in a
    pod means fewer good cards each, worth roughly -0.16..-0.21 per added seat
    in prior work — and it is correlated with neighbour labels by construction,
    so every neighbour effect is reported both as an OLS coefficient net of pod
    gen-4 count and as a within-fixed-count contrast.

    The mirror question runs the same regression over *all* seats: is a seat
    that sits downstream of a gen-4 seat starved relative to one downstream of a
    ``forge-full`` seat?

A2 — build-around traps
    Forge's card scripts carry a hand-written ``AI:RemoveDeck:Random`` line
    (``CardRules.getAiHints().getRemRandomDecks()``) marking cards Forge's own
    deck builders refuse to play in a random/limited deck unless their partners
    showed up. ``LimitedDeckBuilder`` reads it; Forge's *drafter* never does, so
    Forge takes such cards on raw power and then cannot play them. The flag is
    already staged as the ``ai_remove_deck_kind == "Random"`` column of
    ``output/scorer-probes/forge_hints.csv`` (scripts/scorer_probes/forge_hints.py),
    so nothing is re-extracted here.

    The question is whether the RL taught gen-4 to stop taking cards its reward
    pays nothing for. A gen-4 number alone cannot answer that: gen-1 is a
    distillation of Forge and inherits Forge's blindness, so the gen-4-minus-gen-1
    difference is the part attributable to reinforcement learning, and the
    gen-1-minus-forge-full difference is what distillation alone already cost.

A3 — did the training signal drive the training steps?
    The gradient was norm-clipped at 1.0 while pre-clip norms ran 6-12, so every
    optimizer step was effectively direction-normalised to a fixed length. If
    that is the whole story, the per-round policy displacement KL(pi_k||pi_k+1)
    should be uncorrelated with whether the round carried any learning signal
    (reward std, advantage spread, near-zero-advantage fraction) — the run
    drifts at a constant rate regardless, which is a mechanical explanation for
    every run peaking early and then declining.

Usage
-----
    python scripts/draft_probes/d5_corpus.py
    python scripts/draft_probes/d5_corpus.py --out-dir output/draft-probes
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib import stats
from _lib.markdown import print_table
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import cluster_mean_se, ols_cluster
from draft_probes.probe_lib import write_csv

from draft.application.draft_training_common import leave_one_out_rewards
from draft.domain.draft_geometry import DraftGeometry
from draft.infrastructure.draft_record_io import read_records


class Run(NamedTuple):
    """One gen-4 training run: its name, its yardstick-v-forge drafts and its log."""

    name: str
    corpus: Path
    log: Path


LABELS = ("gen4", "gen1", "forge-full")


def fmt_pm(mean: float, se: float, digits: int = 3) -> str:
    if math.isnan(mean):
        return "     n/a"
    return f"{mean:+.{digits}f} +- {se:.{digits}f}"


def stars(beta: float, se: float) -> str:
    if se <= 0 or math.isnan(se):
        return ""
    t = abs(beta / se)
    return "***" if t > 2.58 else "**" if t > 1.96 else "*" if t > 1.64 else ""


def pearson(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Pearson r and its large-sample SE, NaN when degenerate."""
    r = stats.pearson(a, b, min_n=4)
    return r, stats.pearson_fisher_se(r, len(a))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return stats.spearman(a, b, min_n=4)


@dataclass(slots=True)
class SeatRow:
    """One (draft, seat) observation, everything three analyses need."""

    corpus: str
    draft_id: str
    seat: int
    agent: str
    score: float | None
    loo: float | None
    up_agent: str
    down_agent: str
    pod_gen4: int
    n_flagged: int


def pass_neighbours(geo: DraftGeometry) -> tuple[list[int], list[int]]:
    """(downstream, upstream) seat index per seat, for **pack 1**.

    Derived from ``DraftGeometry`` rather than hardcoded: in pack 1 the booster
    seat ``s`` opened is passed to whoever authors its offset-1 pick, which is
    exactly ``seat_of_pick(k, 1)``.
    """
    down = [0] * geo.pod_size
    for seat in range(geo.pod_size):
        k, _ = geo.booster_for_pick(seat, 1, 1)
        down[seat] = geo.seat_of_pick(k, 1)
    up = [0] * geo.pod_size
    for seat, d in enumerate(down):
        up[d] = seat
    return down, up


def load_flagged(hints: Path) -> set[str]:
    """Card names carrying ``AI:RemoveDeck:Random`` (``RemRandomDecks``)."""
    if not hints.exists():
        raise SystemExit(
            f"missing {hints}; run scripts/scorer_probes/forge_hints.py first"
        )
    with hints.open(encoding="utf-8", newline="") as handle:
        return {
            row["name"]
            for row in csv.DictReader(handle)
            if row["ai_remove_deck_kind"] == "Random"
        }


@dataclass(slots=True)
class PickStats:
    """Per-agent pick-level counters for A2."""

    picks: int = 0
    avail: int = 0
    took: int = 0
    avail_choice: int = 0
    took_choice: int = 0
    avail_alt: int = 0
    took_alt: int = 0
    taken_total: int = 0
    taken_in_deck: int = 0


def build_tables(flagged: set[str], runs: list[Run]) -> tuple[list[SeatRow], dict[str, PickStats]]:
    rows: list[SeatRow] = []
    stats: dict[str, PickStats] = defaultdict(PickStats)
    for run, path, _log in runs:
        if not path.exists():
            raise SystemExit(f"missing corpus {path}")
        for record in read_records(path):
            geo = DraftGeometry.from_record(record)
            down, up = pass_neighbours(geo)
            agents = [s.agent for s in record.seats]
            loo = leave_one_out_rewards(record)
            pod_gen4 = sum(1 for a in agents if a == "gen4")

            taken_flagged: list[Counter] = [Counter() for _ in agents]
            for k, booster in enumerate(record.boosters):
                picks = booster.picks
                n = len(picks)
                for j in range(n):
                    seat = geo.seat_of_pick(k, j)
                    agent = agents[seat]
                    st = stats[agent]
                    st.picks += 1
                    card = picks[j]
                    legal = picks[j:]
                    n_flag = sum(1 for c in legal if c in flagged)
                    if n_flag == 0:
                        continue
                    is_flag = card in flagged
                    st.avail += 1
                    st.took += is_flag
                    if len(legal) > 1:                    # not the last card
                        st.avail_choice += 1
                        st.took_choice += is_flag
                    if n_flag < len(legal):               # an unflagged alt existed
                        st.avail_alt += 1
                        st.took_alt += is_flag
                    if is_flag:
                        taken_flagged[seat][card] += 1

            for seat, agent in enumerate(agents):
                deck = Counter(record.seats[seat].deck)
                tf = taken_flagged[seat]
                st = stats[agent]
                st.taken_total += sum(tf.values())
                st.taken_in_deck += sum(min(c, deck[name]) for name, c in tf.items())
                rows.append(SeatRow(
                    corpus=run,
                    draft_id=record.draft_id,
                    seat=seat,
                    agent=agent,
                    score=record.seats[seat].deck_score,
                    loo=loo[seat],
                    up_agent=agents[up[seat]],
                    down_agent=agents[down[seat]],
                    pod_gen4=pod_gen4,
                    n_flagged=sum(tf.values()),
                ))
    return rows, dict(stats)


def pods(rows: list[SeatRow]) -> list[str]:
    """The cluster of each seat: its pod, the corpus-qualified draft."""
    return [f"{r.corpus}/{r.draft_id}" for r in rows]


def dummies(values: list[str], base: str, levels: tuple[str, ...]) -> np.ndarray:
    cols = [ln for ln in levels if ln != base]
    return np.array(
        [[1.0 if v == c else 0.0 for c in cols] for v in values], dtype=float
    ), cols


def regress(
    rows: list[SeatRow],
    neigh: str | tuple[str, ...],
    base: str = "forge-full",
    with_own: bool = False,
    control_crowding: bool = True,
) -> dict:
    y = np.array([r.loo for r in rows], dtype=float)
    neighs = (neigh,) if isinstance(neigh, str) else neigh
    blocks = [np.ones((len(rows), 1))]
    names: list[str] = []
    for nb in neighs:
        D, cols = dummies([getattr(r, nb) for r in rows], base, LABELS)
        blocks.append(D)
        names += [f"{nb}={c}" for c in cols]
    if with_own:
        opp, ocols = dummies([r.agent for r in rows], "forge-full", LABELS)
        blocks.append(opp)
        names += [f"own={c}" for c in ocols]
    if control_crowding:
        blocks.append(np.array([[float(r.pod_gen4)] for r in rows]))
        names.append("pod_gen4_count")
    X = np.hstack(blocks)
    fit = ols_cluster(X, y, pods(rows))
    beta, se = fit.beta, fit.se
    return {
        "n": len(rows),
        "n_clusters": len(set(pods(rows))),
        "base": "+".join(neighs) + f"={base}",
        "terms": [
            {"name": nm, "beta": float(b), "se": float(s), "t": float(b / s) if s else None}
            for nm, b, s in zip(["intercept"] + names, beta, se)
        ],
    }


def within_count_table(rows: list[SeatRow], neigh: str) -> list[dict]:
    """Neighbour contrast held inside each fixed pod gen-4 count."""
    out = []
    by_count: dict[int, list[SeatRow]] = defaultdict(list)
    for r in rows:
        by_count[r.pod_gen4].append(r)
    for count in sorted(by_count):
        sub = by_count[count]
        cell = {"pod_gen4_count": count, "n": len(sub)}
        for label in LABELS:
            grp = [r for r in sub if getattr(r, neigh) == label]
            if not grp:
                cell[label] = None
                continue
            m, s = cluster_mean_se([r.loo for r in grp], pods(grp))
            cell[label] = {"n": len(grp), "mean": m, "se": s}
        out.append(cell)
    return out


def analysis1(rows: list[SeatRow]) -> dict:
    g4 = [r for r in rows if r.agent == "gen4" and r.loo is not None]
    allr = [r for r in rows if r.loo is not None]

    crowd_y = np.array([r.loo for r in g4], dtype=float)
    crowd_X = np.column_stack([np.ones(len(g4)), [r.pod_gen4 for r in g4]])
    crowd = ols_cluster(crowd_X, crowd_y, pods(g4))

    return {
        "n_gen4_seats": len(g4),
        "n_all_seats": len(allr),
        "gen4_mean_loo": dict(zip(("mean", "se"), cluster_mean_se(crowd_y, pods(g4)))),
        "crowding_only": {"slope": float(crowd.beta[1]), "se": float(crowd.se[1])},
        "upstream_gen4seats": regress(g4, "up_agent"),
        "downstream_gen4seats": regress(g4, "down_agent"),
        "joint_gen4seats": regress(g4, ("up_agent", "down_agent")),
        "upstream_gen4seats_nocontrol": regress(g4, "up_agent", control_crowding=False),
        "downstream_gen4seats_nocontrol": regress(
            g4, "down_agent", control_crowding=False),
        "upstream_within_count": within_count_table(g4, "up_agent"),
        "downstream_within_count": within_count_table(g4, "down_agent"),
        "mirror_all_seats_upstream": regress(allr, "up_agent", with_own=True),
        "mirror_all_seats_upstream_nocontrol": regress(
            allr, "up_agent", with_own=True, control_crowding=False),
    }


def rate(num: int, den: int) -> dict:
    if den == 0:
        return {"n": 0, "k": 0, "rate": None, "se": None}
    p = num / den
    return {"n": den, "k": num, "rate": p, "se": math.sqrt(p * (1 - p) / den)}


def analysis2(rows: list[SeatRow], stats: dict[str, PickStats]) -> dict:
    per_agent = {}
    for label in LABELS:
        st = stats.get(label)
        if st is None:
            continue
        per_agent[label] = {
            "picks": st.picks,
            "take_rate_when_available": rate(st.took, st.avail),
            "take_rate_real_choice": rate(st.took_choice, st.avail_choice),
            "take_rate_unflagged_alt": rate(st.took_alt, st.avail_alt),
            "flagged_taken": st.taken_total,
            "flagged_taken_played": rate(st.taken_in_deck, st.taken_total),
        }

    # mean pod-relative score by how many flagged cards the seat drafted
    by_bucket: dict[str, list[dict]] = {}
    for label in LABELS:
        sub = [r for r in rows if r.agent == label and r.loo is not None]
        buckets: dict[str, list[SeatRow]] = defaultdict(list)
        for r in sub:
            n = r.n_flagged
            key = str(n) if n <= 3 else "4+"
            buckets[key].append(r)
        cells = []
        for key in sorted(buckets, key=lambda k: (k == "4+", k)):
            grp = buckets[key]
            m, s = cluster_mean_se([r.loo for r in grp], pods(grp))
            cells.append({"flagged_drafted": key, "n": len(grp), "mean": m, "se": s})
        # within-agent slope of loo on flagged count, clustered
        v = np.array([r.loo for r in sub], dtype=float)
        X = np.column_stack([
            np.ones(len(sub)),
            [r.n_flagged for r in sub],
            [r.pod_gen4 for r in sub],
        ])
        slope = ols_cluster(X, v, pods(sub))
        by_bucket[label] = {
            "cells": cells,
            "mean_flagged_drafted": float(np.mean([r.n_flagged for r in sub])),
            "slope_per_flagged_card": {"beta": float(slope.beta[1]),
                                       "se": float(slope.se[1])},
        }

    diffs = {}
    for key in ("take_rate_when_available", "take_rate_real_choice",
                "take_rate_unflagged_alt", "flagged_taken_played"):
        for a, b in (("gen4", "gen1"), ("gen1", "forge-full"), ("gen4", "forge-full")):
            ra, rb = per_agent[a][key], per_agent[b][key]
            if ra["rate"] is None or rb["rate"] is None:
                continue
            d = ra["rate"] - rb["rate"]
            se = math.sqrt(ra["se"] ** 2 + rb["se"] ** 2)
            diffs[f"{key}:{a}-{b}"] = {"diff": d, "se": se, "z": d / se if se else None}
    return {"per_agent": per_agent, "by_flagged_count": by_bucket, "contrasts": diffs}


_ROUND = re.compile(r"^\[[^\]]+\]\s+round (\d+) \|")
_REWARD = re.compile(
    r"reward\s+: learner seats=(\d+) R mean=([-+][\d.]+) std=([\d.]+) \| "
    r"A std=([\d.]+) \|A\|<0\.1=([\d.]+)% \|A\|>0\.5=([\d.]+)% max\|A\|=([\d.]+)")
_EXPLORE = re.compile(
    r"explore\s+: H=([\d.]+) ppl=([\d.]+) off-argmax=([\d.]+)%")
_MOVE = re.compile(
    r"movement\s+: mean logpi=([-+][\d.]+) policy_loss=([-+][\d.]+) "
    r"grad_norm=([\d.]+) KL\(prev\|\|new\)=([\d.]+) KL\(init\|\|new\)=([\d.]+) "
    r"lr=([\d.eE+-]+)")
_PROGRESS = re.compile(r"progress\s+: anchor margin=([-+][\d.]+).*window=(\d+) drafts")
_BEST = re.compile(r"best anchor margin: ([-+][\d.]+) at round (\d+)")


def parse_log(path: Path) -> tuple[list[dict], dict]:
    """Parse one online-GRPO training log into per-round dicts.

    Rounds are keyed by round number and the **first** occurrence wins: at least
    one of these logs has a hand-written annotation at the bottom that re-quotes
    two earlier rounds verbatim, and those must not become duplicate rows.
    """
    seen: dict[int, dict] = {}
    cur: dict | None = None
    meta: dict = {"path": str(path)}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _ROUND.search(line)
        if m:
            rnd = int(m.group(1))
            cur = None if rnd in seen else {"round": rnd}
            if cur is not None:
                seen[rnd] = cur
            continue
        if (m := _BEST.search(line)):
            meta.setdefault("best_margin", float(m.group(1)))
            meta.setdefault("best_round", int(m.group(2)))
            continue
        if cur is None:
            continue
        if (m := _REWARD.search(line)):
            cur.update(seats=int(m.group(1)), r_mean=float(m.group(2)),
                       r_std=float(m.group(3)), a_std=float(m.group(4)),
                       a_near0=float(m.group(5)) / 100, a_big=float(m.group(6)) / 100,
                       a_max=float(m.group(7)))
        elif (m := _EXPLORE.search(line)):
            cur.update(entropy=float(m.group(1)), ppl=float(m.group(2)),
                       off_argmax=float(m.group(3)) / 100)
        elif (m := _MOVE.search(line)):
            cur.update(mean_logpi=float(m.group(1)), policy_loss=float(m.group(2)),
                       grad_norm=float(m.group(3)), kl_step=float(m.group(4)),
                       kl_init=float(m.group(5)), lr=float(m.group(6)))
        elif (m := _PROGRESS.search(line)):
            cur.update(margin=float(m.group(1)), window=int(m.group(2)))
    rounds = [seen[r] for r in sorted(seen) if "kl_step" in seen[r]]
    return rounds, meta


def analysis3(runs: list[Run]) -> dict:
    out = {"runs": {}, "pooled": {}}
    pooled: dict[str, list[float]] = defaultdict(list)
    for run, _corpus, path in runs:
        if not path.exists():
            raise SystemExit(f"missing log {path}")
        rounds, meta = parse_log(path)
        arr = {k: np.array([r[k] for r in rounds], dtype=float)
               for k in ("round", "kl_step", "kl_init", "r_std", "a_near0",
                         "a_big", "a_max", "grad_norm", "lr", "margin",
                         "entropy", "off_argmax", "a_std", "r_mean")
               if all(k in r for r in rounds)}
        n = len(rounds)
        log_kl = np.log(np.maximum(arr["kl_step"], 1e-12))
        corrs = {}
        for name, x in (("reward_std", arr["r_std"]),
                        ("adv_near_zero_frac", arr["a_near0"]),
                        ("adv_frac_gt_0.5", arr["a_big"]),
                        ("adv_max_abs", arr["a_max"]),
                        ("adv_std", arr.get("a_std", np.zeros(n))),
                        ("grad_norm_preclip", arr["grad_norm"]),
                        ("lr", arr["lr"])):
            r_p, se_p = pearson(arr["kl_step"], x)
            r_s = spearman(arr["kl_step"], x)
            r_l, se_l = pearson(log_kl, x)
            corrs[name] = {
                "pearson_r": r_p, "pearson_se": se_p,
                "spearman_rho": r_s,
                "pearson_r_logKL": r_l, "pearson_se_logKL": se_l,
                "x_mean": float(x.mean()), "x_std": float(x.std()),
            }
        # KL(pi_0||pi_k) accumulation: is it ~linear (constant drift) in rounds?
        acc = {}
        if n > 5:
            lr_change = arr["lr"] != arr["lr"][0]
            acc["kl_init_final"] = float(arr["kl_init"][-1])
            acc["kl_init_at_best"] = (
                float(arr["kl_init"][np.argmin(np.abs(arr["round"] - meta.get(
                    "best_round", arr["round"][-1])))])
                if "best_round" in meta else None)
            acc["r_vs_round_linear"] = pearson(arr["round"], arr["kl_init"])[0]
            acc["r_vs_sqrt_round"] = pearson(
                np.sqrt(arr["round"] + 1), arr["kl_init"])[0]
            acc["mean_kl_step"] = float(arr["kl_step"].mean())
            acc["sum_kl_step"] = float(arr["kl_step"].sum())
            acc["kl_init_over_sum_kl_step"] = (
                acc["kl_init_final"] / acc["sum_kl_step"]
                if acc["sum_kl_step"] else None)
            acc["frac_rounds_after_lr_drop"] = float(lr_change.mean())
        best_round = meta.get("best_round")
        frac = (best_round / arr["round"][-1]) if best_round is not None else None
        out["runs"][run] = {
            "n_rounds_parsed": n,
            "first_round": int(arr["round"][0]),
            "last_round": int(arr["round"][-1]),
            "grad_norm_mean": float(arr["grad_norm"].mean()),
            "grad_norm_p10_p90": [float(np.percentile(arr["grad_norm"], 10)),
                                  float(np.percentile(arr["grad_norm"], 90))],
            "frac_rounds_clipped_at_1.0": float((arr["grad_norm"] > 1.0).mean()),
            "kl_step_mean": float(arr["kl_step"].mean()),
            "kl_step_cv": float(arr["kl_step"].std() / arr["kl_step"].mean()),
            "best_margin": meta.get("best_margin"),
            "best_round": best_round,
            "best_round_frac_of_run": frac,
            "margin_final": float(arr["margin"][-1]),
            "correlations_kl_step_vs": corrs,
            "kl_init_accumulation": acc,
        }
        for key in ("kl_step", "r_std", "a_near0", "a_big", "a_max", "grad_norm"):
            # z-score within run before pooling: runs differ in LR schedule
            v = arr[key]
            pooled[key].extend(((v - v.mean()) / (v.std() or 1.0)).tolist())

    pk = {k: np.array(v) for k, v in pooled.items()}
    out["pooled"] = {
        "n_rounds": len(pk["kl_step"]),
        "note": "each series z-scored within run before pooling",
        "correlations_kl_step_vs": {
            name: dict(zip(("pearson_r", "pearson_se"),
                           pearson(pk["kl_step"], pk[name])))
            for name in ("r_std", "a_near0", "a_big", "a_max", "grad_norm")
        },
    }
    return out


def terms_rows(res: dict) -> list[list]:
    return [[t["name"], f"{t['beta']:+.4f}", f"{t['se']:.4f}", f"{t['t']:+.2f}",
             stars(t["beta"], t["se"])] for t in res["terms"] if t["name"] != "intercept"]


def print_terms(res: dict, title: str) -> None:
    print(f"\n  {title}  (n={res['n']} seats, {res['n_clusters']} draft clusters; "
          f"base {res['base']})")
    print_table(["term", "beta", "se", "t", ""], terms_rows(res), "lrrrl")


def report(a1: dict, a2: dict, a3: dict) -> None:
    line = "=" * 78
    print(line)
    print("D5 - corpus probes: seating geometry, build-around traps, step size")
    print(line)
    if a1:
        report_a1(a1)
    if a2:
        report_a2(a2)
    if a3:
        report_a3(a3)
    print("\n" + line)


def report_a1(a1: dict) -> None:
    print("\n[A1] THE GEOMETRY THE MODEL CANNOT SEE")
    print(f"  pooled over 4 yardstick corpora: {a1['n_all_seats']} seats, "
          f"{a1['n_gen4_seats']} of them gen-4")
    m = a1["gen4_mean_loo"]
    print(f"  gen-4 mean pod-relative deck_score: {fmt_pm(m['mean'], m['se'])}")
    c = a1["crowding_only"]
    print(f"  crowding slope (gen-4 seats, loo ~ pod gen-4 count): "
          f"{c['slope']:+.4f} +- {c['se']:.4f} per added gen-4 seat")
    print("\n  -- gen-4 seats only, neighbour label WITHOUT crowding control --")
    print_terms(a1["upstream_gen4seats_nocontrol"], "(a) pack-1 upstream neighbour")
    print_terms(a1["downstream_gen4seats_nocontrol"], "(b) pack-1 downstream neighbour")
    print("\n  -- same, NET of pod gen-4 count (the crowding control) --")
    print_terms(a1["upstream_gen4seats"], "(a) pack-1 upstream neighbour")
    print_terms(a1["downstream_gen4seats"], "(b) pack-1 downstream neighbour")
    print_terms(a1["joint_gen4seats"], "(a+b) both neighbours in one model")

    for which, key in (("upstream", "upstream_within_count"),
                       ("downstream", "downstream_within_count")):
        print(f"\n  -- (c) within fixed pod gen-4 count: gen-4 seat mean loo by "
              f"{which} label --")
        print_table(["pod g4", "n", *LABELS],
                    [[cell["pod_gen4_count"], cell["n"]]
                     + ["n/a" if not cell[ln] else
                        f"{cell[ln]['mean']:+.3f}+-{cell[ln]['se']:.3f} (n={cell[ln]['n']})"
                        for ln in LABELS]
                     for cell in a1[key] if cell["n"] >= 40], "rr" + "r" * len(LABELS))

    print("\n  -- mirror: ALL seats, own label + pod gen-4 count controlled --")
    print_terms(a1["mirror_all_seats_upstream"],
                "outcome loo ~ upstream neighbour label")


def report_a2(a2: dict) -> None:
    print("\n[A2] BUILD-AROUND TRAPS (AI:RemoveDeck:Random / RemRandomDecks)")
    pa = a2["per_agent"]

    def pct(r: dict) -> str:
        return f"{100 * r['rate']:.2f}%"

    print_table(["agent", "picks", "flagged avail", "take%", "real-choice take% (n)",
                 "unflagged-alt take% (n)"],
                [[ln, pa[ln]["picks"], pa[ln]["take_rate_when_available"]["n"],
                  pct(pa[ln]["take_rate_when_available"]),
                  f"{pct(pa[ln]['take_rate_real_choice'])} "
                  f"(n={pa[ln]['take_rate_real_choice']['n']})",
                  f"{pct(pa[ln]['take_rate_unflagged_alt'])} "
                  f"(n={pa[ln]['take_rate_unflagged_alt']['n']})"] for ln in LABELS],
                "lrrrrr")
    print()
    print_table(["agent", "flagged taken", "ended in 40-card deck", "mean flagged/seat"],
                [[ln, pa[ln]["flagged_taken"],
                  f"{pct(pa[ln]['flagged_taken_played'])} "
                  f"+-{100 * pa[ln]['flagged_taken_played']['se']:.2f}",
                  f"{a2['by_flagged_count'][ln]['mean_flagged_drafted']:.3f}"]
                 for ln in LABELS], "lrrr")
    print("\n  -- contrasts (gen-1 is the distillation-of-Forge control) --")
    print_table(["contrast", "diff (pp)", "se (pp)", "z", ""],
                [[k, f"{100 * v['diff']:+.2f}", f"{100 * v['se']:.2f}", f"{v['z']:+.2f}",
                  stars(v["diff"], v["se"])] for k, v in a2["contrasts"].items()], "lrrrl")
    print("\n  -- mean pod-relative deck_score by flagged cards drafted --")
    rows = []
    for ln in LABELS:
        bb = a2["by_flagged_count"][ln]
        s = bb["slope_per_flagged_card"]
        rows.append([ln, " | ".join(
            f"{c['flagged_drafted']}: {c['mean']:+.3f}+-{c['se']:.3f} (n={c['n']})"
            for c in bb["cells"]),
            f"{s['beta']:+.4f} +- {s['se']:.4f} {stars(s['beta'], s['se'])}"])
    print_table(["agent", "mean loo by flagged drafted",
                 "slope per flagged card (net of crowding)"], rows)


def report_a3(a3: dict) -> None:
    print("\n[A3] DID THE SIGNAL DRIVE THE STEP?")
    for run, d in a3["runs"].items():
        print(f"\n  {run}")
        print(f"    rounds parsed {d['n_rounds_parsed']} "
              f"({d['first_round']}..{d['last_round']}); "
              f"pre-clip grad norm mean {d['grad_norm_mean']:.2f} "
              f"(p10-p90 {d['grad_norm_p10_p90'][0]:.2f}-"
              f"{d['grad_norm_p10_p90'][1]:.2f}); "
              f"{100*d['frac_rounds_clipped_at_1.0']:.1f}% of rounds clipped")
        print(f"    KL(pi_k||pi_k+1) mean {d['kl_step_mean']:.5f} "
              f"(CV {d['kl_step_cv']:.2f})")
        print_table(["vs", "r", "rho", "r(logKL)"],
                    [[name, f"degenerate: constant at {c['x_mean']:.3f}", "", ""]
                     if math.isnan(c["pearson_r"]) else
                     [name, f"{c['pearson_r']:+.3f}+-{c['pearson_se']:.3f}",
                      f"{c['spearman_rho']:+.3f}", f"{c['pearson_r_logKL']:+.3f}"]
                     for name, c in d["correlations_kl_step_vs"].items()], "lrrr")
        acc = d["kl_init_accumulation"]
        print(f"    KL(pi_0||pi_k): final {acc['kl_init_final']:.3f}; "
              f"r vs round {acc['r_vs_round_linear']:+.3f}, "
              f"vs sqrt(round) {acc['r_vs_sqrt_round']:+.3f}; "
              f"sum of per-round KL {acc['sum_kl_step']:.3f} "
              f"(ratio {acc['kl_init_over_sum_kl_step']:.2f})")
        print(f"    best margin {d['best_margin']:+.3f} at round {d['best_round']}"
              f" = {100*d['best_round_frac_of_run']:.0f}% through the run; "
              f"KL(pi_0||pi_k) there {acc['kl_init_at_best']:.3f}; "
              f"final margin {d['margin_final']:+.3f}")
    p = a3["pooled"]
    print(f"\n  pooled ({p['n_rounds']} rounds, {p['note']}):")
    print_table(["KL(pi_k||pi_k+1) vs", "r", "se"],
                [[name, f"{c['pearson_r']:+.3f}", f"{c['pearson_se']:.3f}"]
                 for name, c in p["correlations_kl_step_vs"].items()], "lrr")


def write_csvs(out_dir: Path, a1: dict, a2: dict, a3: dict) -> list[Path]:
    written = []
    if a1:
        written.append(write_a1_csv(out_dir, a1))
    if a2:
        written.append(write_a2_csv(out_dir, a2))
    if a3:
        written.append(write_a3_csv(out_dir, a3))
    return written


def write_a1_csv(out_dir: Path, a1: dict) -> Path:
    p = out_dir / "d5_a1_neighbour_terms.csv"
    write_csv(p, [
        {"model": key, "base": a1[key]["base"], "n": a1[key]["n"],
         "n_clusters": a1[key]["n_clusters"], "term": t["name"],
         "beta": f"{t['beta']:.6f}", "se": f"{t['se']:.6f}",
         "t": "" if t["t"] is None else f"{t['t']:.4f}"}
        for key in ("upstream_gen4seats", "downstream_gen4seats", "joint_gen4seats",
                    "upstream_gen4seats_nocontrol", "downstream_gen4seats_nocontrol",
                    "mirror_all_seats_upstream", "mirror_all_seats_upstream_nocontrol")
        for t in a1[key]["terms"]])
    return p


def write_a2_csv(out_dir: Path, a2: dict) -> Path:
    p = out_dir / "d5_a2_flagged_rates.csv"
    write_csv(p, [
        {"agent": label, "metric": key, "k": d[key]["k"], "n": d[key]["n"],
         "rate": "" if d[key]["rate"] is None else f"{d[key]['rate']:.6f}",
         "se": "" if d[key]["se"] is None else f"{d[key]['se']:.6f}"}
        for label, d in a2["per_agent"].items()
        for key in ("take_rate_when_available", "take_rate_real_choice",
                    "take_rate_unflagged_alt", "flagged_taken_played")])
    return p


def write_a3_csv(out_dir: Path, a3: dict) -> Path:
    p = out_dir / "d5_a3_run_summary.csv"
    rows = []
    for run, d in a3["runs"].items():
        c = d["correlations_kl_step_vs"]
        rows.append({
            "run": run, "n_rounds": d["n_rounds_parsed"],
            "grad_norm_mean": f"{d['grad_norm_mean']:.4f}",
            "kl_step_mean": f"{d['kl_step_mean']:.6f}",
            "corr_kl_step_reward_std": f"{c['reward_std']['pearson_r']:.4f}",
            "corr_kl_step_adv_near0": f"{c['adv_near_zero_frac']['pearson_r']:.4f}",
            "corr_kl_step_adv_max": f"{c['adv_max_abs']['pearson_r']:.4f}",
            "corr_kl_step_grad_norm": f"{c['grad_norm_preclip']['pearson_r']:.4f}",
            "kl_init_final": f"{d['kl_init_accumulation']['kl_init_final']:.4f}",
            "best_margin": d["best_margin"], "best_round": d["best_round"],
            "best_round_frac": f"{d['best_round_frac_of_run']:.4f}",
            "margin_final": f"{d['margin_final']:.4f}",
        })
    write_csv(p, rows)
    return p


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", nargs=3, action="append", required=True,
                    metavar=("NAME", "CORPUS", "LOG"), dest="runs",
                    help="one gen-4 training run: its name, its yardstick-v-forge "
                         "drafts.jsonl and its training log; repeated, in report order")
    ap.add_argument("--forge-hints", type=Path, required=True,
                    help="forge_hints.csv, written by scorer_probes/forge_hints.py.")
    add_out_dir_argument(ap)
    ap.add_argument("--skip", nargs="*", default=[], choices=["a1", "a2", "a3"],
                    help="analyses to skip")
    args = ap.parse_args()
    args.runs = [Run(name, Path(corpus), Path(log)) for name, corpus, log in args.runs]
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    runs: list[Run] = args.runs
    flagged = load_flagged(args.forge_hints)
    print(f"flagged (RemRandomDecks) card names: {len(flagged)}", file=sys.stderr)
    rows, stats = build_tables(flagged, runs)
    print(f"seat rows: {len(rows)}", file=sys.stderr)

    a1 = analysis1(rows) if "a1" not in args.skip else {}
    a2 = analysis2(rows, stats) if "a2" not in args.skip else {}
    a3 = analysis3(runs) if "a3" not in args.skip else {}

    blob = {
        "corpora": [str(r.corpus) for r in runs],
        "logs": [str(r.log) for r in runs],
        "n_flagged_names": len(flagged),
        "a1_seating_geometry": a1,
        "a2_build_around_traps": a2,
        "a3_step_vs_signal": a3,
    }
    out_json = args.out_dir / "d5_corpus.json"
    out_json.write_text(json.dumps(blob, indent=2), encoding="utf-8")
    written = write_csvs(args.out_dir, a1, a2, a3)

    report(a1, a2, a3)
    print(f"wrote {out_json}")
    for p in written:
        print(f"wrote {p}")


if __name__ == "__main__":
    sys.exit(main())
