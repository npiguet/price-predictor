"""Label-side artifact / mediation analyses (a-h) on the P0.4 aggregate.

Reads ``l_mediation_table.pkl`` (written by ``l_mediation.py``), joins the
pre-built card feature table and the Forge hint table, and writes
``l_report.md`` plus ``l_channels.csv``, section b's three-channel
decomposition as numbers, into ``--out-dir``.

CPU only, seconds to run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib.markdown import utf8_console  # noqa: E402
from _lib.probe_run import add_out_dir_argument, run_probe  # noqa: E402
from _lib.stats import weighted_mean as wmean  # noqa: E402
from l_analyze_parts.artifacts import artifacts  # noqa: E402
from l_analyze_parts.blacklist import blacklist  # noqa: E402
from l_analyze_parts.cast_lift import cast_lift_anatomy  # noqa: E402
from l_analyze_parts.channels import channels, forge_mirror  # noqa: E402
from l_analyze_parts.frame import load  # noqa: E402
from l_analyze_parts.game_length import game_length  # noqa: E402
from l_analyze_parts.noise_floor import noise_floor  # noqa: E402
from l_analyze_parts.report import MIN_N, SD_PLAY_SCORE, Corpus, Report  # noqa: E402
from l_analyze_parts.set_scores import set_scores  # noqa: E402
from l_analyze_parts.verification import verification  # noqa: E402

CHANNELS_NAME = "l_channels.csv"
REPORT_NAME = "l_report.md"


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mediation-table", type=Path, required=True,
                    help="l_mediation_table.pkl, the label-side aggregate (l_mediation.py).")
    ap.add_argument("--card-table", type=Path, required=True,
                    help="card_table.pkl, the per-card feature table (p0b_card_table.py).")
    ap.add_argument("--forge-hints", type=Path, required=True,
                    help="forge_hints.csv from scorer_probes/forge_hints.py.")
    ap.add_argument("--winnability-labels", type=Path, required=True,
                    help="winnability-labels.txt, the label snapshot section 0 verifies against.")
    add_out_dir_argument(ap)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def analysis_corpus(args: argparse.Namespace) -> Corpus:
    df, med, meta = load(args)
    C = df[df.n_in_deck >= MIN_N].copy()  # main analysis frame
    return Corpus(df, C, med, meta, wmean(C.m, C.wt), wmean(C.w, C.wt))


def header(rep: Report, corpus: Corpus) -> None:
    meta = corpus.meta
    rep.say("# Label-side artifact & mediation analysis (P0.4 + R3/R4/R9 label halves)")
    rep.say()
    rep.say(f"Corpus: `{meta['corpus']}`  ")
    rep.say(f"Games: **{meta['n_games']:,}**, distinct cards: **{len(corpus.df):,}** "
            f"(cards with n_in_deck ≥ {MIN_N}: {len(corpus.C):,}).  ")
    rep.say(f"Effect sizes in label-SD units use SD(play_score) = {SD_PLAY_SCORE}.")
    rep.say()


def run(args: argparse.Namespace) -> None:
    utf8_console()
    corpus = analysis_corpus(args)
    rep = Report()
    header(rep, corpus)
    verification(rep, corpus, args.winnability_labels)
    artifacts(rep, corpus)
    channels(rep, corpus, args.out_dir / CHANNELS_NAME)
    forge_mirror(rep, corpus)
    game_length(rep, corpus)
    set_scores(rep, corpus.meta)
    noise_floor(rep, corpus)
    cast_lift_anatomy(rep, corpus.C)
    blacklist(rep, corpus.C, corpus.mbar)

    report = args.out_dir / REPORT_NAME
    report.write_text("\n".join(rep.lines), encoding="utf-8")
    print(f"\nwrote {report}")


if __name__ == "__main__":
    sys.exit(main())
