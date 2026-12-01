"""Post-hoc slices behind the prose numbers of 2026-08-27-scorer-preferences.md
that no t*-script prints directly. Run after t0/t1/t2 have produced their CSVs.

Sections (``--section all`` default), one module each in
``post_hoc_slices_parts/``:
  t0        score by builder; within-set/method Spearman; per-set score offsets;
            dynamic-range split; duplicates-within-method
  decks     nonbasic lands per deck by builder file; gen4-512 color-count
            distribution and per-set extremes; snow-basics/Wastes count
  t2class   card-class slices of t2_card_values.csv (tricks, counterspells,
            removal split, planeswalkers, vehicles, token-makers, X-cost,
            hybrid) + text-length partial regression
  t1color   on/off-color decomposition of t1_add_deltas.csv + multi-face slice
  colors    splash economics and the color-count census of the gen4-512
            builds; writes post_hoc_colors.json
  addrobust GPU: add-a-card robustness on forge-best (non-scorer-built) decks
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.probe_run import add_out_dir_argument, run_probe
from scorer_probes import probe_lib as pl
from scorer_probes.post_hoc_slices_parts import addrobust, colors, decks, t0, t1color, t2class

SECTIONS = {"t0": t0.run, "decks": decks.run, "t2class": t2class.run,
            "t1color": t1color.run, "colors": colors.run,
            "addrobust": addrobust.run}


def main() -> int | None:
    ap = argparse.ArgumentParser()
    pl.add_scorer_arguments(ap)
    ap.add_argument("--decks-gen4-512", type=Path, required=True,
                    help="generated-decks-gen4-512.txt")
    ap.add_argument("--decks-gen4-256", type=Path, required=True,
                    help="generated-decks-gen4-256.txt")
    ap.add_argument("--decks-gen5", type=Path, required=True, help="generated-decks-gen5.txt")
    ap.add_argument("--gen0-match-file", type=Path, required=True,
                    help="match-outcomes-gen0.txt.gz, whose forge-best decks addrobust reads.")
    ap.add_argument("--t0-decks", type=Path, required=True,
                    help="t0_decks.csv, written by t0_landscape.py.")
    ap.add_argument("--card-values", type=Path, required=True,
                    help="t2_card_values.csv, written by t2_marginal_values.py.")
    ap.add_argument("--t1-deltas", type=Path, required=True,
                    help="t1_add_deltas.csv, written by t1_meansum.py.")
    add_out_dir_argument(ap)
    ap.add_argument("--section", default="all", choices=["all", *SECTIONS])
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    for name, fn in SECTIONS.items():
        if args.section in ("all", name):
            print(f"\n########## {name} ##########")
            fn(args)


if __name__ == "__main__":
    sys.exit(main())
