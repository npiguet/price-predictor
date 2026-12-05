"""T4's printed markdown report: one section per probe, read from the results
each ``analyze_*`` returns."""

from __future__ import annotations

from _lib.markdown import print_table
from scorer_probes.t4_synergy_parts.context import mean_pm, summary_cell
from scorer_probes.t4_synergy_parts.probe_c import RUNGS


def by_int_key(d: dict) -> list:
    return sorted(d.items(), key=lambda kv: int(kv[0]))


def a_header(res: dict) -> None:
    print("\n## P-A -- dose-response Delta-Delta (payoff vs control, "
          "enabler dose 0..kmax)\n")
    print(f"entries used: {res['n_entries']}  entry-context cells: {res['n_cells']}")
    cov = res["coverage"]
    print(f"contexts: {cov['cells_preferred_method']}/{res['n_cells']} from "
          f"preferred methods, {cov['cells_enabler_oncolor']} with all enabler "
          f"colors on-color, {cov['cells_control_oncolor']} with the control "
          f"on-color; mismatch arm on {cov['cells_with_mismatch_arm']} cells "
          f"({cov['cells_mismatch_same_set']} same-set)")
    if res["skipped_entries"]:
        print("skipped entries:")
        for s in res["skipped_entries"]:
            print(f"  - {s['payoff']} ({s['set']}): {s['reason']}")


def a_overall(res: dict) -> None:
    o = res["overall"]
    print()
    print_table(["statistic (mean over entries)", "value"], [
        ["Delta-dose = d(kmax) - d(0)", summary_cell(o["ddose"])],
        ["slope of d(k) over k", summary_cell(o["slope"])],
        ["d(0) = m_pay(0) - m_ctl(0) (standalone gap)", summary_cell(o["d0_raw_quality_gap"])],
        ["d(kmax)", summary_cell(o["d_max"])],
        ["payoff dose m_pay(kmax) - m_pay(0)", summary_cell(o["payoff_dose"])],
        ["control dose m_ctl(kmax) - m_ctl(0)", summary_cell(o["control_dose"])],
        ["Delta-dose (cell level, unpooled)", summary_cell(res["cell_level"]["ddose"])],
    ])
    print()
    print_table(["dose k", "m_pay(k)", "m_ctl(k)", "d(k)"], [
        [k, mean_pm(row["m_pay"]), mean_pm(row["m_ctl"]),
         f"{mean_pm(row['d'])} (n={row['d']['n']})"]
        for k, row in by_int_key(res["dose_curve"])])


def a_splits(res: dict) -> None:
    print()
    split_rows = [[f"strength={st}", summary_cell(row["ddose"]), f"{row['d0']['mean']:+.4f}"]
                  for st, row in res["by_strength"].items()]
    split_rows += [[f"family={fam} ({row['n_entries']})", summary_cell(row["ddose"]),
                    f"{row['d0']['mean']:+.4f}"]
                   for fam, row in sorted(res["by_family"].items(),
                                          key=lambda kv: -kv[1]["ddose"]["mean"])]
    print_table(["split", "Delta-dose", "d(0)"], split_rows)


def a_mismatched(res: dict) -> None:
    m = res["mismatched"]
    print("\n### matched vs MISMATCHED enablers (the leakage control)\n")
    print(f"entries with a mismatched arm: {m['n_entries']}")
    print_table(["arm", "Delta-dose", "payoff dose"], [
        ["matched enablers", summary_cell(m["matched_ddose"]),
         summary_cell(m["matched_payoff_dose"])],
        ["mismatched enablers", summary_cell(m["mismatched_ddose"]),
         summary_cell(m["mismatched_payoff_dose"])],
        ["paired difference", summary_cell(m["paired_diff"]),
         summary_cell(m["payoff_dose_paired_diff"])],
        ["paired diff (cell level)", summary_cell(m["cell_level_paired_diff"]), ""],
    ])
    print("  [matched ~ mismatched => generic deck-quality / color drift, "
          "not synergy]")
    print("  [the 'payoff dose' column alone is NOT a synergy measure: it moves "
          "with anything the enablers do to the deck. Only the Delta-dose "
          "column (payoff minus its same-set control in the same slot) is.]")


def a_extremes(res: dict) -> None:
    top = sorted(res["per_entry"], key=lambda r: -r["ddose"])
    for title, rows in (("top-5 entries by Delta-dose", top[:5]), ("bottom-5 entries", top[-5:])):
        print()
        print_table([title, "set", "family", "Delta-dose +/- SE", "n"], [
            [r["payoff"], r["set"], r["family"], f"{r['ddose']:+.4f} +/- {r['ddose_se']:.4f}",
             r["n_ctx"]] for r in rows])


def report_a(res: dict) -> None:
    a_header(res)
    a_overall(res)
    a_splits(res)
    a_mismatched(res)
    a_extremes(res)


def report_b(res: dict) -> None:
    print("\n## P-B -- duplicates ladder (k copies of A vs k marginal-matched "
          "distinct cards)\n")
    print(f"units (card x context): {res['n_units']}  distinct cards: {res['n_cards']}")
    print(f"single-swap matching error |dX - dA|: {summary_cell(res['match_err'])}")
    print()
    rows = [[k, summary_cell(row["copy"]), summary_cell(row["distinct"]),
             summary_cell(row["copy_minus_distinct"])]
            for k, row in res["by_k"].items()]
    t = res["totals"]
    rows.append(["total (k=3)", summary_cell(t["copy"]), summary_cell(t["distinct"]),
                 summary_cell(t["copy_minus_distinct"])])
    print_table(["k", "copy marginal", "distinct marginal", "copy - distinct"], rows)
    print("  [k=1 is matched by construction; flat copy marginals across k=2,3 "
          "and copy ~ distinct => no duplicate penalty/bonus]")


def net_cell(s: dict | None) -> str:
    s = s or {}
    return f"{s.get('mean', float('nan')):+.3f}" if s.get("n") else "-"


def c_by_base(res: dict) -> None:
    if not res["by_base_removal"]:
        return
    print()
    print_table(["base removal", "n"] + [f"net({r:+d})" for r in RUNGS], [
        [b, row["n"]] + [net_cell(row["net"].get(r)) for r in RUNGS]
        for b, row in by_int_key(res["by_base_removal"])])


def report_c(res: dict) -> None:
    print("\n## P-C -- removal-share ladder (fixed size, on-color, q-matched)\n")
    print(f"decks: {res['n_decks']}  base removal count: "
          f"{res['base_removal']['mean']:.2f} +/- {res['base_removal']['se']:.2f} "
          f"(share {res['removal_share']['mean']:.3f})")
    print()
    print_table(["rung r", "realized removal", "delta vs base", "net of neutral swap"], [
        [f"{r:+d}", f"{row['realized_removal']['mean']:.2f} "
                    f"({row['realized_minus_base']['mean']:+.2f})",
         summary_cell(row["delta"]), summary_cell(row["net_of_neutral"])]
        for r, row in res["by_rung"].items()])
    print()
    print_table(["neutral swaps", "delta vs base"],
                [[n, summary_cell(row)] for n, row in by_int_key(res["neutral"])])
    c_by_base(res)
    print("  [net > 0 on one side and < 0 on the other => interior optimum; "
          "all net ~ 0 => the scorer has no removal-share opinion]")
    print("  [net(r>0): removal vs q-matched non-removal INTO the same slots; "
          "net(r<0): losing the worst removal nonland card vs the worst q-matched "
          "non-removal nonland card]")
