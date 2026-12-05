"""T4: does the gen-4 sealed scorer detect SYNERGY?

The scorer is permutation-invariant and behaves like a mean over per-card
representations (T6-P2b: PMA attention entropy 0.999993; T5: shuffling the
text<->det binding inside a deck barely moves validation accuracy). Under a
strict mean, a card's contribution cannot depend on its deckmates, so synergy
-- if the model has any -- must live in the SAB layers shifting a *payoff's*
contextual value as the density of its *enablers* rises.

Three probes, all fixed-deck-size swap designs (every deck in a comparison has
exactly the same number of cards, so the 23-nonland-card size prior found in T1 can
never leak into a contrast):

P-A  dose-response Delta-Delta (the headline).
     For a curated payoff/enabler/control triple (synergy_pairs.json) and real
     same-set context decks, swap k enablers into the deck's k worst slots,
     then measure what the payoff is worth in that deck vs what a same-set,
     non-synergistic control card is worth in the SAME slot:
         m_pay(k) = s(D_k + payoff) - s(D_k)
         m_ctl(k) = s(D_k + control) - s(D_k)
         d(k)     = m_pay(k) - m_ctl(k)
         Delta-dose = d(kmax) - d(0)      [payoff-vs-control gap, dosed]
     d(k) removes the same filler card in both arms, so Delta-dose is a clean
     double difference: it cancels both the filler's own value and the
     payoff/control standalone-quality gap.
     MISMATCHED-ENABLER ARM: the same dose is repeated with the enablers of a
     DIFFERENT entry (different mechanism family, same count, preferably same
     set). If the payoff's marginal rises just as much with mismatched
     enablers, the "synergy" is generic deck-quality / color drift.

P-B  duplicates ladder.
     Swap k copies of one card A into the k worst slots (k = 1..3) and compare
     the per-copy marginal against k DISTINCT cards whose single-swap marginal
     in that same context was matched to A's (measured in a pre-pass). Flat,
     equal marginals = the model neither penalises nor rewards duplicates
     beyond what mean-pooling implies.

P-C  removal-share ladder (role balance).
     Push a deck's removal count from -2 to +3 by q-matched, on-color, same-set
     swaps and ask whether the score has an interior optimum in removal share.
     Every rung is a swap, and T3 established that ANY swap out of a built deck
     costs about -0.40, so each rung is also paired against a NEUTRAL control
     that swaps the same number of cards without changing the removal count.
     Net-of-neutral therefore reads as:
       r > 0: same slots vacated, removal swapped in instead of a q-matched
              non-removal card -> "is a removal card worth more in that slot?"
       r < 0: a q-matched non-removal card replaces the deck's worst removal
              nonland card instead of its worst non-removal nonland card -> "does losing a
              removal nonland card cost more than losing an equally-labelled other?"

Read-only w.r.t. the repo and the Y: drive. `--smoke` runs everything tiny on
CPU. Results land in t4_results.json plus a printed markdown summary.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.jsonio import read_json, write_json
from _lib.probe_run import add_out_dir_argument, run_probe
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import CardBook, DeckBank, Preset
from scorer_probes.t4_synergy_parts.context import (
    PREFERRED_METHODS,
    DeckCaps,
    Setup,
    build_set_pools,
    collect_context_decks,
)
from scorer_probes.t4_synergy_parts.entries import SynergyEntry, prepare_entries
from scorer_probes.t4_synergy_parts.probe_a import DoseCell, analyze_a, probe_a
from scorer_probes.t4_synergy_parts.probe_b import (
    BUnit,
    analyze_b,
    pick_b_cards,
    probe_b_ladders,
    probe_b_prepass,
)
from scorer_probes.t4_synergy_parts.probe_c import CUnit, analyze_c, probe_c
from scorer_probes.t4_synergy_parts.report import report_a, report_b, report_c

SEED = 42

PAIRS_JSON = pl.DATA_DIR / "synergy_pairs.json"
OUT_NAME = "t4_results.json"

SIZES = {
    "entries": Preset(0, 6),
    "contexts": Preset(8, 2),
    "b_cards": Preset(30, 4),
    "b_contexts": Preset(4, 2),
    "c_decks": Preset(150, 20),
    "cap_pref": Preset(220, 40),
    "cap_other": Preset(90, 20),
    "device": Preset(None, "cpu"),
    "batch": Preset(1024, 128),
}


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    pl.add_scorer_arguments(ap)
    pl.add_match_files_argument(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny CPU run: 6 entries x 2 contexts, 4 P-B cards, "
                         "20 P-C decks")
    ap.add_argument("--only", default="ABC", help="subset of probes to run")
    ap.add_argument("--entries", type=int, default=None)
    ap.add_argument("--contexts", type=int, default=None)
    ap.add_argument("--b-cards", type=int, default=None)
    ap.add_argument("--b-contexts", type=int, default=None)
    ap.add_argument("--b-cands", type=int, default=20,
                    help="single-swap candidates measured per P-B unit")
    ap.add_argument("--c-decks", type=int, default=None)
    ap.add_argument("--cap-pref", type=int, default=None,
                    help="context decks per set from preferred methods")
    ap.add_argument("--cap-other", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=None,
                    help=f"Output file (default: {OUT_NAME} in --out-dir).")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def usable_entries(raw: list[dict], book: CardBook,
                   n_entries: int) -> tuple[list[SynergyEntry], list[dict]]:
    """The usable entries (``n_entries`` of them spread over the file when
    set) and the dropped ones."""
    entries, dropped = prepare_entries(raw, book)
    print(f"entries: {len(raw)} in file, {len(entries)} usable, "
          f"{len(dropped)} dropped")
    for d in dropped:
        print(f"  dropped {d['payoff']} ({d['set']}): {d['reason']}")
    if n_entries and n_entries < len(entries):
        stride = len(entries) / n_entries          # spread over sets/families
        entries = [entries[int(i * stride)] for i in range(n_entries)]
        print(f"  smoke subset: {[e.payoff for e in entries]}")
    return entries, dropped


def make_setup(args: argparse.Namespace, book: CardBook, sets_needed: list[str]) -> Setup:
    print(f"collecting context decks for {len(sets_needed)} sets "
          f"(cap {args.cap_pref} preferred + {args.cap_other} other per set) ...", flush=True)
    decks_by_set = collect_context_decks(book, args.match_files, set(sets_needed),
                                         DeckCaps(args.cap_pref, args.cap_other))
    return Setup(book, DeckBank(lambda n: book.get(n).emb), decks_by_set,
                 build_set_pools(decks_by_set))


@dataclass
class Plan:
    """The decks each requested probe added to the bank."""

    a_cells: list[DoseCell] | None = None
    a_skipped: list[dict] | None = None
    b_units: list[BUnit] | None = None
    c_units: list[CUnit] | None = None


def plan_b(args: argparse.Namespace, setup: Setup) -> list[BUnit]:
    b_cards_sel = pick_b_cards(setup, args.b_cards)
    print(f"P-B: {len(b_cards_sel)} cards "
          f"{[c['card'] for c in b_cards_sel][:6]}{' ...' if len(b_cards_sel) > 6 else ''}",
          flush=True)
    units = probe_b_prepass(b_cards_sel, setup, args.b_contexts, args.b_cands)
    print(f"P-B: {len(units)} card x context units (pre-pass)", flush=True)
    return units


def plan(args: argparse.Namespace, sections: set[str], entries: list[SynergyEntry],
         setup: Setup) -> Plan:
    out = Plan()
    if "A" in sections:
        out.a_cells, out.a_skipped = probe_a(entries, setup, args.contexts)
        print(f"P-A: {len(out.a_cells)} entry-context cells "
              f"({len(out.a_skipped)} entries skipped)", flush=True)
    if "B" in sections:
        out.b_units = plan_b(args, setup)
    if "C" in sections:
        out.c_units = probe_c(setup, args.c_decks, random.Random(SEED))
        print(f"P-C: {len(out.c_units)} deck units", flush=True)
    return out


def score_and_report(p: Plan, setup: Setup, probe: pl.Probe, batch: int) -> dict:
    """Score the planned decks (P-B's ladders in a second round, once its
    pre-pass is scored), then analyze and report each probe."""
    bank = setup.bank
    print(f"round 1: {len(bank.keys)} distinct decks to score", flush=True)
    bank.score_pending(probe, batch=batch, label="round1")
    ladders = probe_b_ladders(p.b_units or [], bank)
    if p.b_units:
        print(f"round 2: {len(bank.keys)} distinct decks total "
              f"(+{len(bank.keys) - len(bank.scores)} new)", flush=True)
        bank.score_pending(probe, batch=batch, label="round2")
    results = {}
    if p.a_cells is not None:
        results["A_dose_response"] = analyze_a(p.a_cells, bank, p.a_skipped)
        report_a(results["A_dose_response"])
    if p.b_units is not None:
        results["B_duplicates"] = analyze_b(ladders, bank)
        report_b(results["B_duplicates"])
    if p.c_units is not None:
        results["C_removal_share"] = analyze_c(p.c_units, bank, setup.book)
        report_c(results["C_removal_share"])
    return results


def meta(args: argparse.Namespace, probe: pl.Probe, raw: list[dict],
         entries: tuple[list[SynergyEntry], list[dict]]) -> dict:
    """The run's settings and its entries, usable and dropped."""
    usable, dropped = entries
    return {
        "seed": SEED, "smoke": args.smoke, "device": probe.device,
        "sections": sorted(set(args.only.upper())), "n_entries_file": len(raw),
        "n_entries_usable": len(usable), "dropped_entries": dropped,
        "n_contexts_per_entry": args.contexts, "b_cards": args.b_cards,
        "b_contexts": args.b_contexts, "c_decks": args.c_decks,
        "cap_pref": args.cap_pref, "cap_other": args.cap_other,
    }


def run(args: argparse.Namespace) -> None:
    pl.apply_presets(args, SIZES)
    if args.out is None:
        args.out = args.out_dir / OUT_NAME
    sections = set(args.only.upper())
    t_start = time.time()
    raw = read_json(PAIRS_JSON)

    print(f"t4_synergy: smoke={args.smoke} sections={''.join(sorted(sections))} "
          f"seed={SEED} entries={args.entries or 'all'} contexts={args.contexts}")
    probe = pl.Probe.from_args(args, device=args.device)
    print(f"device={probe.device} d_model={probe.d_model}", flush=True)
    book = CardBook.from_args(probe, args, q_fallback="median")
    print(f"label fallback (corpus median shrunk_play_score): {book.q_fallback:+.5f}")

    entries, dropped = usable_entries(raw, book, args.entries)
    sets_needed = sorted({e.set for e in entries})
    setup = make_setup(args, book, sets_needed)
    results: dict = {"meta": {
        **meta(args, probe, raw, (entries, dropped)),
        "sets": sets_needed, "n_context_decks": len(setup.all_decks),
        "checkpoint": str(args.scorer_checkpoint), "pairs_json": str(PAIRS_JSON),
        "match_files": [str(path) for path in args.match_files],
        "preferred_methods": list(PREFERRED_METHODS),
    }}
    results.update(score_and_report(plan(args, sections, entries, setup), setup, probe,
                                    args.batch))

    n_decks = len(setup.bank.keys)
    results["meta"]["n_distinct_decks_scored"] = n_decks
    results["meta"]["runtime_s"] = round(time.time() - t_start, 1)
    write_json(args.out, results, digits=6)
    print(f"\nwrote {args.out}  ({n_decks} decks scored, {time.time() - t_start:.1f}s)")


if __name__ == "__main__":
    sys.exit(main())
