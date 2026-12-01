"""T4 P-A, dose-response Delta-Delta: an entry's payoff against its control in
the same slot of a same-set deck, as 0..kmax of its enablers are swapped in,
with a mismatched-enabler arm as the leakage control."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from _lib.stats import mean_se
from scorer_probes.probe_lib import DeckBank, swapped
from scorer_probes.t4_synergy_parts.context import ContextDeck, Setup, summarize
from scorer_probes.t4_synergy_parts.entries import Mismatch, SynergyEntry, pick_mismatch

MAX_DOSE = 3     # enablers swapped in at the top of the dose
MIN_CONTEXTS = 3  # an entry needs this many usable contexts (or --contexts, if fewer)
POOLED = ("ddose", "slope", "d0", "d_max", "pay_dose", "ctl_dose", "mis_ddose", "mis_pay_dose")


@dataclass(frozen=True)
class Arm:
    """The bank indices of a dosed deck, and of it with the payoff or the
    control in the next filler slot."""

    base: int
    pay: int
    ctl: int

    def margins(self, bank: DeckBank) -> tuple[float, float]:
        """``(m_pay, m_ctl)``: what the payoff and the control add."""
        b = bank.score(self.base)
        return bank.score(self.pay) - b, bank.score(self.ctl) - b


def add_arm(bank: DeckBank, ctx: ContextDeck, enablers: list[str], e: SynergyEntry) -> Arm:
    """The arm with ``enablers`` in the worst fillers, payoff or control next."""
    f = ctx.fillers
    repl = {f[j]: enabler for j, enabler in enumerate(enablers)}
    slot = f[len(enablers)]
    return Arm(bank.add(swapped(ctx.names, repl)),
               bank.add(swapped(ctx.names, {**repl, slot: e.payoff})),
               bank.add(swapped(ctx.names, {**repl, slot: e.control})))


@dataclass(frozen=True)
class Dose:
    """One entry's enablers, the mismatch arm's, and the decks it may use."""

    ei: int
    e: SynergyEntry
    kmax: int
    mis: Mismatch | None
    enab_colors: frozenset[str]

    @property
    def enablers(self) -> list[str]:
        return self.e.enablers[:self.kmax]

    @property
    def block(self) -> set[str]:
        """Cards a context deck may not already hold."""
        return {self.e.payoff, self.e.control} | set(self.enablers)

    def flaw(self, d: ContextDeck) -> str | None:
        """Why ``d`` cannot host this dose; None when it can."""
        if not d.on_colour(self.e.payoff_colors):
            return "colors_missing"
        if d.nameset & self.block:
            return "already_has_a_card"
        if len(d.fillers) < self.kmax + 1:
            return "too_few_filler_slots"
        return None

    def rank(self, d: ContextDeck) -> tuple:
        """Preferred methods first, then contexts that also cover the enabler /
        control colors; "relax to any method" is what the stable sort does
        automatically once fewer than n_ctx preferred contexts qualify."""
        return (not d.preferred, not d.on_colour(self.enab_colors),
                not d.on_colour(self.e.control_colors), d.did)


@dataclass(frozen=True)
class DoseCell:
    """One entry in one context: the dose arms 0..kmax and the mismatch arm."""

    dose: Dose
    ctx: ContextDeck
    n_available: int
    arms: dict[int, Arm]
    mis: Arm | None

    def head(self) -> dict:
        e, ctx = self.dose.e, self.ctx
        return {"entry": self.dose.ei, "payoff": e.payoff, "set": e.set,
                "family": e.family, "strength": e.strength, "ctx": ctx.did,
                "method": ctx.method, "kmax": self.dose.kmax,
                "preferred_ctx": ctx.preferred, "n_available": self.n_available,
                "enab_oncolor": bool(ctx.on_colour(self.dose.enab_colors)),
                "ctl_oncolor": bool(ctx.on_colour(e.control_colors))}


def add_cell(setup: Setup, dose: Dose, ctx: ContextDeck, n_available: int) -> DoseCell:
    bank, e = setup.bank, dose.e
    arms = {k: add_arm(bank, ctx, dose.enablers[:k], e) for k in range(dose.kmax + 1)}
    mis = None
    if dose.mis is not None and not (ctx.nameset & set(dose.mis.enablers)):
        mis = add_arm(bank, ctx, dose.mis.enablers, e)
    return DoseCell(dose, ctx, n_available, arms, mis)


def skip_record(e: SynergyEntry, ok: list, pool: list, why: Counter) -> dict:
    return {"payoff": e.payoff, "set": e.set, "n_available": len(ok),
            "n_same_set_decks": len(pool),
            "reason": f"only {len(ok)} usable contexts ({len(pool)} same-set decks; {dict(why)})"}


def entry_cells(setup: Setup, dose: Dose, n_ctx: int) -> tuple[list[DoseCell], dict | None]:
    """The entry's cells in its best ``n_ctx`` contexts, or its skip record."""
    pool = setup.decks_by_set.get(dose.e.set, [])
    flaws = [dose.flaw(d) for d in pool]
    why = Counter(f for f in flaws if f is not None)
    ok = sorted((d for d, f in zip(pool, flaws) if f is None), key=dose.rank)
    if len(ok) < min(MIN_CONTEXTS, n_ctx):
        return [], skip_record(dose.e, ok, pool, why)
    return [add_cell(setup, dose, ctx, len(ok)) for ctx in ok[:n_ctx]], None


def probe_a(entries: list[SynergyEntry], setup: Setup,
            n_ctx: int) -> tuple[list[DoseCell], list[dict]]:
    """Build every P-A deck. Returns (cells, skipped)."""
    cells, skipped = [], []
    for ei, e in enumerate(entries):
        kmax = min(MAX_DOSE, len(e.enablers))
        enab_colors = frozenset().union(*[setup.book.get(n).colors for n in e.enablers[:kmax]])
        dose = Dose(ei, e, kmax, pick_mismatch(entries, ei, kmax), enab_colors)
        got, skip = entry_cells(setup, dose, n_ctx)
        cells += got
        skipped += [skip] if skip else []
    return cells, skipped


def mis_fields(c: DoseCell, bank: DeckBank, d0: float, m_pay0: float) -> dict:
    """The mismatch arm's columns of a cell row; none without the arm."""
    if c.mis is None:
        return {}
    mp, mc = c.mis.margins(bank)
    return {"mis_d": mp - mc, "mis_ddose": (mp - mc) - d0, "mis_pay_dose": mp - m_pay0,
            "mis_family": c.dose.mis.family, "mis_same_set": c.dose.mis.same_set}


def cell_row(c: DoseCell, bank: DeckBank) -> dict:
    """One entry-context cell's dose curve and double differences."""
    kmax = c.dose.kmax
    m_pay, m_ctl = {}, {}
    for k, arm in c.arms.items():
        m_pay[k], m_ctl[k] = arm.margins(bank)
    d = {k: m_pay[k] - m_ctl[k] for k in m_pay}
    ks = sorted(d)
    return {
        **c.head(),
        "m_pay": {k: m_pay[k] for k in ks},
        "m_ctl": {k: m_ctl[k] for k in ks},
        "d0": d[0], "d_max": d[kmax],
        "ddose": d[kmax] - d[0],
        "pay_dose": m_pay[kmax] - m_pay[0],
        "ctl_dose": m_ctl[kmax] - m_ctl[0],
        "slope": float(np.polyfit(ks, [d[k] for k in ks], 1)[0]),
        **mis_fields(c, bank, d[0], m_pay[0]),
    }


def entry_counts(rows: list[dict]) -> dict:
    """How an entry's cells split: preferred, on-colour, with a mismatch arm."""
    return {"n_preferred_ctx": sum(r["preferred_ctx"] for r in rows),
            "n_enab_oncolor": sum(r["enab_oncolor"] for r in rows),
            "n_ctl_oncolor": sum(r["ctl_oncolor"] for r in rows),
            "mis_family": next((r["mis_family"] for r in rows if "mis_family" in r), None),
            "n_mis_same_set": sum(1 for r in rows if r.get("mis_same_set"))}


def entry_row(e: SynergyEntry, ei: int, rows: list[dict]) -> dict:
    """An entry's cells pooled: per-field means with their SE and count."""
    agg = {"entry": ei, "payoff": e.payoff, "control": e.control,
           "set": e.set, "family": e.family, "strength": e.strength,
           "mechanism": e.mechanism, "n_ctx": len(rows),
           "kmax": rows[0]["kmax"],
           "n_available_ctx": rows[0]["n_available"],
           **entry_counts(rows)}
    for fld in POOLED:
        agg[fld], agg[fld + "_se"], agg[fld + "_n"] = mean_se([r.get(fld) for r in rows])
    agg["matched_minus_mismatched"], _, _ = mean_se(
        [r["ddose"] - r["mis_ddose"] for r in rows if "mis_ddose" in r])
    return agg


def coverage(per_cell: list[dict]) -> dict:
    return {
        "cells_preferred_method": sum(r["preferred_ctx"] for r in per_cell),
        "cells_enabler_oncolor": sum(r["enab_oncolor"] for r in per_cell),
        "cells_control_oncolor": sum(r["ctl_oncolor"] for r in per_cell),
        "cells_with_mismatch_arm": sum(1 for r in per_cell if "mis_ddose" in r),
        "cells_mismatch_same_set": sum(1 for r in per_cell if r.get("mis_same_set")),
        "methods": dict(Counter(r["method"] for r in per_cell)),
    }


def column(rows: list[dict], fld: str) -> dict:
    """``summarize`` of one field over ``rows`` (it drops None and non-finite)."""
    return summarize([r.get(fld) for r in rows])


def overall(per_entry: list[dict]) -> dict:
    return {
        "ddose": column(per_entry, "ddose"),
        "slope": column(per_entry, "slope"),
        "d0_raw_quality_gap": column(per_entry, "d0"),
        "d_max": column(per_entry, "d_max"),
        "payoff_dose": column(per_entry, "pay_dose"),
        "control_dose": column(per_entry, "ctl_dose"),
    }


def by_strength(per_entry: list[dict]) -> dict:
    out = {}
    for st in sorted({r["strength"] for r in per_entry}):
        rows = [r for r in per_entry if r["strength"] == st]
        out[st] = {"ddose": column(rows, "ddose"), "d0": column(rows, "d0")}
    return out


def by_family(per_entry: list[dict]) -> dict:
    out = {}
    for fam in sorted({r["family"] for r in per_entry}):
        rows = [r for r in per_entry if r["family"] == fam]
        out[fam] = {"n_entries": len(rows), "ddose": column(rows, "ddose"),
                    "d0": column(rows, "d0")}
    return out


def dose_curve(per_cell: list[dict]) -> dict:
    """Mean m_pay(k), m_ctl(k), d(k) at each dose k (cell level)."""
    out = {}
    for k in range(MAX_DOSE + 1):
        mp = [r["m_pay"][k] for r in per_cell if k in r["m_pay"]]
        mc = [r["m_ctl"][k] for r in per_cell if k in r["m_ctl"]]
        if mp:
            out[k] = {"m_pay": summarize(mp), "m_ctl": summarize(mc),
                      "d": summarize([a - b for a, b in zip(mp, mc)])}
    return out


def paired(rows: list[dict], matched: str, mis: str) -> dict:
    """``summarize`` of the matched minus the mismatched field, row by row."""
    return summarize([r[matched] - r[mis] for r in rows])


def mismatched(per_entry: list[dict], per_cell: list[dict]) -> dict:
    have_mis = [r for r in per_entry if r["mis_ddose_n"] > 0]
    return {
        "n_entries": len(have_mis),
        "matched_ddose": column(have_mis, "ddose"),
        "mismatched_ddose": column(have_mis, "mis_ddose"),
        "paired_diff": paired(have_mis, "ddose", "mis_ddose"),
        "matched_payoff_dose": column(have_mis, "pay_dose"),
        "mismatched_payoff_dose": column(have_mis, "mis_pay_dose"),
        "payoff_dose_paired_diff": paired(have_mis, "pay_dose", "mis_pay_dose"),
        "cell_level_paired_diff": paired([r for r in per_cell if "mis_ddose" in r],
                                         "ddose", "mis_ddose"),
    }


def analyze_a(cells: list[DoseCell], bank: DeckBank, skipped: list[dict]) -> dict:
    per_cell = [cell_row(c, bank) for c in cells]
    entry = {c.dose.ei: c.dose.e for c in cells}
    by_entry: dict[int, list[dict]] = defaultdict(list)
    for r in per_cell:
        by_entry[r["entry"]].append(r)
    per_entry = [entry_row(entry[ei], ei, rows) for ei, rows in sorted(by_entry.items())]
    return {
        "n_entries": len(per_entry),
        "n_cells": len(per_cell),
        "skipped_entries": skipped,
        "coverage": coverage(per_cell),
        "overall": overall(per_entry),
        "cell_level": {"ddose": column(per_cell, "ddose"),
                       "d0_raw_quality_gap": column(per_cell, "d0")},
        "by_strength": by_strength(per_entry),
        "by_family": by_family(per_entry),
        "mismatched": mismatched(per_entry, per_cell),
        "dose_curve": dose_curve(per_cell),
        "per_entry": per_entry,
        "per_cell": per_cell,
    }
