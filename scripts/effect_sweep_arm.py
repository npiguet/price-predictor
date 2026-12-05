"""Train and probe one effect-model sweep arm, keeping its whole record in its run directory.

Usage::

    python -u scripts/effect_sweep_arm.py --run-dir models/effects/gen3/effect-model/<run>/ \\
        --corpus <curated corpus> --vocab-path <vocabulary> \\
        --keyword-definitions <keyword table> --winnability-labels <winnability-label file> \\
        --altered-card-scripts <altered-card tree> --probe-set-dir <selection-set directory> \\
        --cache-dir output/effects/<gen>/cache/<run> \\
        --reports-out output/effects/<gen>/reports/<run> \\
        -- <train-effect-model flags>

``--keyword-definitions`` goes to ``train-effect-model`` and ``--winnability-labels`` to
``evaluate-effect-model``; the freeze takes ``--probe-set-dir`` as its
``--reports-dir``. Every path is named, none defaults (the artifact layout).

Everything after ``--`` goes to ``train-effect-model`` as given. The arm's run
directory then holds:

- ``latest.pt`` and the timestamped checkpoints;
- ``resume.pt``, rewritten after every training epoch, which ``--resume``
  continues from when the training step was interrupted;
- one log per step (``arm.log``, ``train.log``, ``encode.log``,
  ``evaluate.log``, ``probes-<script>.log``, ``knowledge-probes.log``), each
  opening with the exact command line that produced it and the commit it ran
  at. A rerun appends to a step's log under its own command line.

Outside the run directory, under ``output/`` (the layout's places):

- ``--cache-dir``, the ability cache this checkpoint encoded
  (``output/effects/<gen>/cache/<run>/``), so one arm's probes never read
  another arm's cache;
- ``--reports-out``, the embedding-probe and knowledge-probe report
  directories and the evaluation's pictures, under ``evaluation/``
  (``output/effects/<gen>/reports/<run>/``).

Both flags are required, and a path with no ``output`` directory in it is
refused.

The selection set is frozen once per curated corpus, before any arm trains,
and shared by every arm, so it stays in ``output/effects/reports/``; the first
arm on a corpus freezes it (``--freeze-probe-set``) before its training step.
"""

from __future__ import annotations

import argparse
import datetime
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_PROBES = (
    "build_texts", "effect_profiles", "pca_directions",
    "linear_probes", "type_merging", "neighbours", "keyword_expansion",
)
STEPS = ("freeze", "train", "encode", "evaluate", "embedding-probes", "knowledge-probes")


def git_state() -> str:
    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False,
        )
        return result.stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=no")
    return f"{git('rev-parse', 'HEAD')}{' (uncommitted changes)' if dirty else ''}"


def header(command: list[str]) -> str:
    started = datetime.datetime.now().isoformat(timespec="seconds")
    return f"$ {shlex.join(command)}\n# commit {git_state()}, started {started}\n"


def run_logged(command: list[str], log: Path) -> int:
    """Run ``command``, copying its merged output to the console and to ``log``."""
    with log.open("a", encoding="utf-8") as out:
        out.write(header(command))
        out.flush()
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            out.write(line)
            out.flush()
        code = process.wait()
        out.write(f"# exit {code}, ended {datetime.datetime.now().isoformat(timespec='seconds')}\n")
    return code


def plan(args: argparse.Namespace, train_args: list[str]) -> list[tuple[str, list[str], str]]:
    """``(step, command, log name)`` for every command the arm runs, in order."""
    python = [sys.executable, "-u"]
    run_dir = args.run_dir
    checkpoint = str(run_dir / "latest.pt")
    abilities = str(args.cache_dir)
    reports = str(args.reports_out)
    probe = ["--checkpoint", checkpoint, "--abilities-root", abilities]
    pictures = ["--output", str(args.reports_out / "evaluation")]
    # Without the altered-card tree an altered-card record resolves to no ability text in
    # training, encoding and evaluation alike, and nothing reports it.
    altered_cards = ["--altered-card-scripts", str(args.altered_card_scripts)]
    knowledge = python + [str(Path("scripts") / "effect_knowledge_probes" / "run.py")]
    commands = []
    if args.freeze_probe_set:
        # The freeze reads the corpus alone and comes before training, which
        # refuses a corpus without a selection set.
        commands.append(("freeze", knowledge + [
            "--freeze-probe-set", "--corpus", str(args.corpus),
            "--reports-dir", str(args.probe_set_dir),
            "--probe-set-dir", str(args.probe_set_dir)], "freeze-selection-set.log"))
    commands += [
        ("train", python + ["-m", "effects", "train-effect-model",
                            "--corpus", str(args.corpus),
                            "--vocab-path", str(args.vocab_path),
                            "--keyword-definitions", str(args.keyword_definitions),
                            *altered_cards,
                            "--model-output", str(run_dir),
                            # The control score reads the set the freeze wrote.
                            "--reports-dir", str(args.probe_set_dir), *train_args,
                            *(["--resume"] if args.resume else [])], "train.log"),
        ("encode", python + ["-m", "effects", "encode-abilities",
                             "--checkpoint", checkpoint, *altered_cards,
                             "--output-root", abilities],
         "encode.log"),
        ("evaluate", python + ["-m", "effects", "evaluate-effect-model", *probe, *altered_cards,
                               "--winnability-labels", str(args.winnability_labels),
                               "--reports-dir", str(args.probe_set_dir), *pictures],
         "evaluate.log"),
    ]
    for script in EMBEDDING_PROBES:
        commands.append((
            "embedding-probes",
            python + [str(Path("scripts") / "effect_embedding_probes" / f"{script}.py"),
                      *probe, "--reports-dir", reports,
                      *(altered_cards if script == "build_texts" else [])],
            f"probes-{script}.log",
        ))
    commands.append(("knowledge-probes", knowledge + [
        *probe, "--reports-dir", reports, "--probe-set-dir", str(args.probe_set_dir)],
        "knowledge-probes.log"))
    return commands


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    if "--" in argv:
        split = argv.index("--")
        own, train_args = argv[:split], argv[split + 1:]
    else:
        own, train_args = argv, []
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="the arm's checkpoint directory, passed as --model-output")
    parser.add_argument("--corpus", type=Path, required=True,
                        help="curated dataset every arm trains on")
    parser.add_argument("--vocab-path", type=Path,
                        required=True,
                        help="the vocabulary build-corpus was given")
    parser.add_argument("--keyword-definitions", type=Path, required=True,
                        help="the keyword table build-corpus was given, passed to "
                             "train-effect-model")
    parser.add_argument("--winnability-labels", type=Path, required=True,
                        help="the winnability-label file evaluate-effect-model reads")
    parser.add_argument("--altered-card-scripts", type=Path,
                        required=True,
                        help="the altered-card tree build-corpus was given")
    parser.add_argument("--from-step", choices=STEPS[1:], default="train",
                        help="skip the steps before this one, e.g. after a crash")
    parser.add_argument("--probe-set-dir", type=Path, required=True,
                        help="where the shared selection set lives")
    parser.add_argument("--cache-dir", type=Path, required=True,
                        help="the ability cache's directory, under output/ "
                             "(output/effects/<gen>/cache/<run>)")
    parser.add_argument("--reports-out", type=Path, required=True,
                        help="the probe reports' directory, and the evaluation's "
                             "under evaluation/, under output/ "
                             "(output/effects/<gen>/reports/<run>)")
    parser.add_argument("--freeze-probe-set", action="store_true",
                        help="freeze the corpus's selection set before training "
                             "(first arm on a corpus)")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted training step from the "
                             "resume.pt it left in --run-dir, then run the rest")
    return parser.parse_args(own), train_args


def _overwrites_trained_arm(args: argparse.Namespace) -> bool:
    return (args.from_step == "train" and not args.resume
            and (args.run_dir / "latest.pt").exists())


def _outside_output(args: argparse.Namespace) -> str | None:
    """The refusal for a derived-file directory with no ``output`` in its path, or ``None``."""
    for flag, path in (("--cache-dir", args.cache_dir), ("--reports-out", args.reports_out)):
        if "output" not in Path(path).parts:
            return f"{flag} {path} is not under output/ (artifact-layout)"
    return None


def _resume_refusal(args: argparse.Namespace) -> str | None:
    """Why ``--resume`` cannot continue this arm, or ``None``."""
    if not args.resume:
        return None
    if args.from_step != "train":
        return "--resume continues the training step; drop --from-step"
    if not (args.run_dir / "resume.pt").exists():
        return f"{args.run_dir} holds no resume.pt to continue from"
    return None


def _refusal(args: argparse.Namespace, train_args: list[str]) -> str | None:
    """Why the arm cannot start with these arguments, or ``None``."""
    run_dir: Path = args.run_dir
    early = _outside_output(args) or _resume_refusal(args)
    if early is not None:
        return early
    if _overwrites_trained_arm(args):
        return (f"{run_dir} already holds a trained arm; pick another --run-dir, "
                "continue its training with --resume, or skip to a later step "
                "with --from-step")
    if args.from_step == "train" and not train_args:
        return "pass the arm's train-effect-model flags after --"
    return None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args, train_args = parse_args(argv)
    run_dir: Path = args.run_dir
    refusal = _refusal(args, train_args)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 2
    from price_predictor.infrastructure.run_manifest import ScriptRun, run_script

    # Every step's command writes into this directory too and appends itself
    # to the same manifest: the arm is one run.
    return run_script(
        run_dir, lambda: _run(args, train_args, argv),
        ScriptRun(script=__file__, argv=argv, inputs=[
            args.corpus, args.probe_set_dir, args.keyword_definitions, args.winnability_labels,
        ]),
    )


def _run(args: argparse.Namespace, train_args: list[str], argv: list[str]) -> int:
    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    arm_log = run_dir / "arm.log"
    with arm_log.open("a", encoding="utf-8") as out:
        out.write(header([sys.executable, "-u", __file__, *argv]))
    first = STEPS.index(
        "freeze" if args.freeze_probe_set and args.from_step == "train" else args.from_step)
    for step, command, log in plan(args, train_args):
        if STEPS.index(step) < first:
            continue
        with arm_log.open("a", encoding="utf-8") as out:
            out.write(f"{datetime.datetime.now():%H:%M:%S} {step}: {log}\n")
        code = run_logged(command, run_dir / log)
        if code != 0:
            with arm_log.open("a", encoding="utf-8") as out:
                again = {"train": "--resume", "freeze": "--freeze-probe-set"}.get(
                    step, f"--from-step {step}")
                out.write(f"{datetime.datetime.now():%H:%M:%S} {step} failed "
                          f"(exit {code}); continue with {again}\n")
            return code
    with arm_log.open("a", encoding="utf-8") as out:
        out.write(f"{datetime.datetime.now():%H:%M:%S} arm complete\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
