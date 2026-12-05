"""Tier-0 build: join table, split, probes, equivalence classes, gates.

Runs every one-time computation the gen-4 encoder study's later probes
depend on, caches the artifacts in ``--out-dir`` (the battery's run
directory, which every later probe reads them from), and writes the
validation report to ``p0_report.md`` there.

    .venv/Scripts/python.exe -u scripts/encoder_probes/p0_build.py <flags>
    .venv/Scripts/python.exe -u scripts/encoder_probes/p0_build.py <flags> --smoke

``--smoke`` runs the same pipeline on a 2,000-card sample, on CPU, with a
tiny alpha grid — enough to prove the wiring without touching the GPU.
``--force`` rebuilds the cached join table and corpus matrix.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_lib as pl  # noqa: E402
from _lib.jsonio import write_json  # noqa: E402
from _lib.markdown import md_table, utf8_console  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402

REPORT_NAME = "p0_report.md"


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _split_sizes_from_log(path: Path) -> tuple[int, int] | None:
    """Pull ``Card-level split: N training / M validation`` out of the training log."""
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "Card-level split:" in line:
            body = line.split("Card-level split:", 1)[1]
            training = int(body.split("training")[0].strip())
            validation = int(body.split("/", 1)[1].split("validation")[0].strip())
            return training, validation
    return None


def _frame_table(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """A frame as a pipe table: floats to ``floatfmt``, NaN and None blank."""
    def cell(v):
        if isinstance(v, float):
            return "" if v != v else floatfmt.format(v)
        return "" if v is None else str(v)

    return md_table(list(frame.columns),
                    [[cell(v) for v in row] for row in frame.itertuples(index=False, name=None)])


# ── sections ────────────────────────────────────────────────────────────


def section_join(join: pd.DataFrame, labels: dict, unjoined_csv: Path) -> str:
    unjoined = pd.read_csv(unjoined_csv) if unjoined_csv.exists() else pd.DataFrame()
    methods = join["join_method"].value_counts()
    lines = [
        "## Join rate",
        "",
        f"- Label rows in `winnability-labels.txt`: **{len(labels)}**",
        f"- Joined to a converted `.txt` + cached `.npz`: **{len(join)}** "
        f"({100 * len(join) / len(labels):.3f}%)",
        f"- Rows with a missing `.npz`: **{int(join['npz_path'].isna().sum())}**",
        f"- Unjoined: **{len(unjoined)}**",
        "",
        md_table(["join method", "rows"], methods.items()),
        "", "### Unjoined rows", "",
    ]
    if len(unjoined):
        lines.append(_frame_table(unjoined))
    else:
        lines.append("_none_")
    dups = join[join["dup_group"]]
    lines += [
        "",
        "### Two label rows, one card file",
        "",
        "The same card spelled two ways across corpus eras. Both rows keep "
        "their labels; `is_primary` is False on the lower-`n_in_deck` member "
        "and every probe fit filters on it.",
        "",
    ]
    if len(dups):
        lines.append(_frame_table(
            dups[["name", "txt_path", "n_in_deck", "is_primary"]]
            .assign(txt_path=lambda d: [Path(p).name for p in d["txt_path"]])
        ))
    else:
        lines.append("_none_")
    return "\n".join(lines)


def section_split(split: tuple[set[str], set[str]], join: pd.DataFrame,
                  training_log: Path) -> str:
    logged = _split_sizes_from_log(training_log)
    got = (len(split[0]), len(split[1]))
    counts = join["split"].value_counts()
    lines = [
        "## Training/validation split reconstruction",
        "",
        "Rebuilt by importing `encoder_split._split_cards` and feeding it "
        "`WinnabilityLabels` reconstructed from the label snapshot — the snapshot is "
        "written immediately before the split, so it is the run's own label map.",
        "",
        md_table(["source", "training", "validation"], [
            ["training log", logged[0] if logged else "?", logged[1] if logged else "?"],
            ["reconstruction", got[0], got[1]],
            ["join table (reconstruction minus unjoined rows)",
             int(counts.get("training", 0)), int(counts.get("validation", 0))],
        ]),
        "",
    ]
    if logged and tuple(logged) == got:
        lines.append("**Exact match** — the honest probe's validation set is the "
                     "encoder's own validation set.")
    else:
        lines.append("**MISMATCH** — treat the split as a labelled fallback, "
                     "not as the encoder's own partition.")
    return "\n".join(lines)


def section_bitexact(runner: pl.EncoderRunner, join: pd.DataFrame, n: int = 20) -> str:
    rng = random.Random(42)
    paths = [Path(p) for p in rng.sample(list(join["txt_path"]), n)]
    result = runner.check_bit_exact(paths)
    verdict = "**bit-exact**" if result["n_exact"] == result["n"] else "**MISMATCH**"
    return "\n".join([
        "## Re-encode fidelity",
        "",
        f"{result['n_exact']}/{result['n']} random cards re-encode to their "
        f"cached `.npz` text dims {verdict} "
        f"(max |Δ| = {result['max_abs_diff']:.3g}).",
        "",
        "The cache was written one card at a time on CPU, padded to "
        "`max_seq_len`; that configuration is reproduced by "
        "`EncoderRunner.encode_texts(..., exact=True)`. Batching or moving to "
        "CUDA shifts the last bits (max |Δ| ≈ 5e-7, ~1e-5 of a text dim's "
        "spread) — fine for probe read-off, fatal for an equality check.",
    ])


def section_probes(metrics: pd.DataFrame) -> str:
    lines = ["## Probe metrics", ""]
    lines += [
        "Ridge from the 512-dim pooled card vector to each shrunk label. "
        "**fidelity** fits on every joined card (the read-off model for "
        "counterfactual edits); **honest** fits on the encoder's own training "
        "split only, so its `validation_r2` / `validation_pearson` are unrecycled. "
        "`w` = per-label `n/(n+20)` sample weights (the training objective's), "
        "`u` = unweighted. `played_rate@logit` is the same label fitted in "
        "logit space with the rate clipped to [1e-3, 1−1e-3].",
        "",
        "Read `cv_r2` and `validation_r2` as different questions, not as a discrepancy. "
        "`cv_r2` holds out probe folds drawn from every card, four fifths of "
        "which the *encoder* trained on — so the embedding itself already "
        "carries those labels. `validation_r2` holds out cards the encoder never saw. "
        "The gap between them (0.71 → 0.37 on `play_score`) is the R2 "
        "memorization-vs-generalization result arriving early, not a bug: use "
        "the fidelity fit only to read off counterfactual *edits*, and the "
        "honest `validation_r2` for any claim about unseen cards.",
        "",
    ]
    for mode in ("fidelity", "honest"):
        for weighted in (True, False):
            sub = metrics[(metrics["mode"] == mode) & (metrics["weighted"] == weighted)]
            if not len(sub):
                continue
            lines += [
                f"### {mode} / {'weighted' if weighted else 'unweighted'}",
                "",
                _frame_table(sub[[
                    "probe", "alpha", "n_fit", "cv_r2", "in_sample_r2",
                    "training_r2", "validation_r2", "validation_pearson",
                ]].rename(columns={"in_sample_r2": "insample_r2"})),
                "",
            ]
    return "\n".join(lines)


def section_classes(classes: list[dict], variances: list[dict], emb_check: dict) -> str:
    sizes = pd.Series([c["size"] for c in classes])
    dist = sizes.value_counts().sort_index()
    lines = [
        "## Equivalence classes (R2 input)",
        "",
        "Joined cards grouped by identical name-stripped **token sequence** — "
        "the encoder's literal input. Members are indistinguishable to the "
        "encoder by construction, so their label spread is irreducible noise "
        "plus whatever the labels see that the text does not.",
        "",
        f"- Classes with ≥2 members: **{len(classes)}**",
        f"- Cards inside a class: **{int(sizes.sum())}** "
        f"({100 * sizes.sum() / max(1, emb_check['n_cards']):.1f}% of joined cards)",
        f"- Largest class: **{int(sizes.max()) if len(sizes) else 0}**",
        "",
        md_table(["class size", "classes"], dist.items()),
        "",
        "### Embedding identity check",
        "",
        f"{emb_check['n_checked']} classes checked; "
        f"{emb_check['n_identical']} have bit-identical member embeddings "
        f"(max within-class |Δ| = {emb_check['max_abs_diff']:.3g}). Same token "
        "ids and the same padding must give the same vector, so anything else "
        "would mean the cache is stale relative to the checkpoint.",
        "",
        "### Variance decomposition — `shrunk_play_score`",
        "",
        "`min_n` is an `n_in_deck` floor applied to class members. Raising it "
        "separates irreducible noise from mere under-observation: a card seen "
        "eighty times has a noisy label a bigger corpus would sharpen.",
        "",
    ]
    headers = ["min_n", "classes", "members", "within-class var", "within SD", "member var",
               "corpus var", "explainable (vs members)", "explainable (vs corpus)"]
    rows = [[var["min_n"], var["n_classes"], var["n_members"],
             f"{var['within_class_var']:.3e}", f"{var['noise_sd']:.4f}",
             f"{var['member_var']:.3e}", f"{var['corpus_var']:.3e}",
             f"{var['explainable_fraction_vs_members']:.3f}",
             f"{var['explainable_fraction_vs_corpus']:.3f}"]
            for var in variances if var]
    lines.append(md_table(headers, rows or [[""] * len(headers)]))
    lines += [
        "",
        "Read the corpus-relative column with care: functional reprints skew "
        "toward simple commons, so their within-class noise samples the "
        "low-complexity end of the corpus rather than all of it. The "
        "members-relative column is the tighter bound, and the one to quote.",
    ]
    return "\n".join(lines)


def section_manifold(stats: dict) -> str:
    q = stats["quantiles"]
    lines = [
        "## Manifold gate",
        "",
        "Cosine distance from each real card to its nearest *other* real card, "
        "over all 512-dim cached embeddings. An edited card that sits beyond "
        "the 95th percentile has left the cloud the encoder was fitted on, and "
        "a probe read-off there is extrapolation.",
        "",
        md_table(["quantile", "cosine distance"],
                 [[name, f"{value:.5f}"] for name, value in q.items()]),
    ]
    lines += [
        "",
        f"**Off-manifold gate (p95): {q['p95']:.5f}**  ",
        f"mean {stats['mean']:.5f}; {stats['n_zero']} cards sit within 1e-6 of "
        "another card — the functional reprints, whose distance is exactly "
        "zero up to float32 normalisation.",
    ]
    return "\n".join(lines)


def section_external(join: pd.DataFrame) -> str:
    lines = ["## External joins", ""]
    if "ai_remove_deck" in join.columns:
        hinted = int(join["has_forge_hint"].sum())
        blacklisted = int(
            pd.to_numeric(join["ai_remove_deck"], errors="coerce").fillna(0).sum()
        )
        ranked = int(pd.to_numeric(join["draft_rank"], errors="coerce").notna().sum())
        lines += [
            f"- `scripts/scorer_probes/forge_hints.csv` matched **{hinted}** rows "
            f"({100 * hinted / len(join):.1f}%): **{blacklisted}** carry Forge's "
            f"`ai_remove_deck` blacklist flag, **{ranked}** carry a human draft rank.",
        ]
    else:
        lines.append(
            "- `forge_hints.csv` is absent — regenerate it with "
            "`scripts/scorer_probes/forge_hints.py` (needs the sibling "
            "`../forge` checkout)."
        )
    years = pd.to_numeric(join["first_year"], errors="coerce")
    if years.notna().any():
        rarity = join["first_rarity"].value_counts()
        lines += [
            f"- `AllPrintings.json` matched **{int(years.notna().sum())}** rows "
            f"({100 * years.notna().mean():.1f}%) with an earliest printing "
            f"({int(years.min())}–{int(years.max())}).",
            "",
            md_table(["earliest-printing rarity", "cards"], rarity.items()),
        ]
    else:
        lines.append("- `AllPrintings.json` was not scanned.")
    return "\n".join(lines)


def section_placebo(placebo: dict) -> str:
    lines = [
        "## Placebo edits",
        "",
        "Meaning-preserving rewrites whose probe shift is the null any real "
        "counterfactual has to clear. Encoded on the study's default path "
        "(batched, GPU when present), so the ~5e-7 batching noise is inside "
        "every number below.",
        "",
        md_table(["edit", "applicable cards", "median |Δplay_score|", "p95 |Δ|", "max |Δ|"],
                 [[kind, 0, "", "", ""] if s["n"] == 0 else
                  [kind, s["n"], f"{s['median']:.5f}", f"{s['p95']:.5f}", f"{s['max']:.5f}"]
                  for kind, s in placebo["edits"].items()]),
    ]
    lines += [
        "",
        f"Sampled from {placebo['n_sampled']} cards; the fidelity/weighted "
        f"`play_score` probe reads off the edit. Label SD for scale: "
        f"{placebo['label_sd']:.5f}.",
    ]
    return "\n".join(lines)


# ── build ───────────────────────────────────────────────────────────────


def compute_embedding_identity(
    classes: list[dict], join: pd.DataFrame, limit: int = 200,
) -> dict:
    """Confirm class members really do share one cached embedding."""
    checked = classes[:limit]
    max_diff = 0.0
    identical = 0
    for cls in checked:
        matrix = pl.load_embedding_matrix(cls["names"], join)
        diff = float(np.abs(matrix - matrix[0]).max())
        max_diff = max(max_diff, diff)
        identical += int(diff == 0.0)
    return {
        "n_checked": len(checked),
        "n_identical": identical,
        "max_abs_diff": max_diff,
        "n_cards": len(join),
    }


def compute_manifold_stats(paths: pl.EncoderPaths, join: pd.DataFrame) -> dict:
    keys, matrix = pl.corpus_embedding_matrix(paths.cards_path, paths.corpus_matrix)
    index = {k: i for i, k in enumerate(keys)}
    rows = np.array([index[pl.corpus_key(p, paths.cards_path)] for p in join["txt_path"]])
    query = matrix[rows]
    dist, _ = pl.manifold_distance(query, matrix, self_rows=rows)
    qs = [0.5, 0.75, 0.9, 0.95, 0.99]
    return {
        "quantiles": {"p05": float(np.quantile(dist, 0.05)),
                      **{f"p{int(q * 100)}": float(np.quantile(dist, q)) for q in qs}},
        "mean": float(dist.mean()),
        "n_zero": int((dist < 1e-6).sum()),
        "distances": dist,
    }


@dataclass(frozen=True)
class PlaceboSample:
    """How many cards the placebo null samples, its encode batch and its seed."""

    n_sample: int = 400
    batch_size: int = 64
    seed: int = 42


@dataclass(frozen=True)
class PlaceboInputs:
    """What the placebo null reads: the run's paths, the encoder and the joined cards."""

    paths: pl.EncoderPaths
    runner: pl.EncoderRunner
    join: pd.DataFrame


def compute_placebo_null(
    inputs: PlaceboInputs, probe: pl.LabelProbe, *, sample: PlaceboSample = PlaceboSample(),
) -> dict:
    paths, runner, join = inputs.paths, inputs.runner, inputs.join
    rng = random.Random(sample.seed)
    files = rng.sample(list(join["txt_path"]), min(sample.n_sample, len(join)))
    freq = pl.subtype_frequencies(paths.cards_path, paths.subtype_cache)
    base_texts = [Path(p).read_text(encoding="utf-8", errors="replace") for p in files]
    base = probe.predict(runner.encode_texts(base_texts, batch_size=sample.batch_size))
    out: dict[str, dict] = {}
    for kind in ("swap_static", "subtype_swap", "swap_ability_lines"):
        idxs, texts = [], []
        for i, text in enumerate(base_texts):
            edited = pl.placebo_edits(text, freq)[kind]
            if edited is not None:
                idxs.append(i)
                texts.append(edited)
        if not texts:
            out[kind] = {"n": 0}
            continue
        shifted = probe.predict(runner.encode_texts(texts, batch_size=sample.batch_size))
        delta = np.abs(shifted - base[idxs])
        out[kind] = {
            "n": len(texts),
            "median": float(np.median(delta)),
            "p95": float(np.quantile(delta, 0.95)),
            "max": float(delta.max()),
        }
    return {"edits": out, "n_sampled": len(files)}


# ── the build's steps ───────────────────────────────────────────────────


@dataclass(frozen=True)
class BuildMode:
    """The ``--smoke`` switch: every size the full build and the smoke run differ in."""

    smoke: bool

    def pick(self, smoke_value, full_value):
        return smoke_value if self.smoke else full_value


@dataclass(frozen=True)
class Build:
    """Everything the report is written from."""

    labels: dict
    join: pd.DataFrame
    bitexact: str
    metrics: pd.DataFrame
    classes: list[dict]
    variances: list[dict]
    emb_check: dict
    manifold: dict
    placebo: dict


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = pl.probe_parser(__doc__, encoder=True)
    parser.add_argument("--training-log", type=Path, required=True,
                        help="The encoder training run's console log, read for its "
                             "'Card-level split:' line (a missing file reports '?').")
    parser.add_argument("--smoke", action="store_true",
                        help="2,000-card CPU sanity run; writes no report")
    parser.add_argument("--force", action="store_true",
                        help="rebuild the cached join table and corpus matrix")
    parser.add_argument("--no-printings", action="store_true",
                        help="skip the AllPrintings.json scan")
    return parser.parse_args(argv)


def _build_join(args: argparse.Namespace, paths: pl.EncoderPaths) -> tuple[dict, pd.DataFrame]:
    _log("loading labels")
    labels = pl.load_labels(paths.winnability_labels)

    _log("building join table")
    join = pl.build_join(paths, force=args.force, with_printings=not args.no_printings)
    if args.smoke:
        join = join.sample(2000, random_state=42).sort_values("name").reset_index(drop=True)

    _log(f"joined {len(join)} / {len(labels)} label rows")
    return labels, join


def _check_encoder(paths: pl.EncoderPaths, join: pd.DataFrame,
                   mode: BuildMode) -> tuple[pl.EncoderRunner, str]:
    _log("loading encoder")
    runner = pl.EncoderRunner(*paths.encoder(), device=mode.pick("cpu", None))
    bitexact = section_bitexact(runner, join, n=mode.pick(5, 20))
    print(bitexact)
    return runner, bitexact


def _fit_probe_sets(paths: pl.EncoderPaths, join: pd.DataFrame, embeddings: np.ndarray,
                    mode: BuildMode) -> list:
    _log("fitting probes")
    folds = mode.pick(2, 5)
    alphas = mode.pick((1.0, 10.0), pl.ALPHA_GRID)
    probe_sets = []
    for probe_mode in ("fidelity", "honest"):
        for weighted in (True, False):
            ps = pl.fit_probes(join, embeddings, config=pl.ProbeConfig(
                mode=probe_mode, weighted=weighted, folds=folds, alphas=alphas))
            probe_sets.append(ps)
            if not mode.smoke:
                pl.save_probes(ps, paths.out_dir)
            _log(f"  {ps.key}: "
                 + " ".join(f"{k}={v.metrics.get('validation_r2', float('nan')):.3f}"
                            for k, v in ps.probes.items()))
    return probe_sets


def _probe_metrics(paths: pl.EncoderPaths, probe_sets: list, mode: BuildMode) -> pd.DataFrame:
    metrics = pl.probe_metrics_frame(probe_sets)
    if not mode.smoke:
        metrics.to_csv(paths.out_dir / "probe_metrics.csv", index=False)
    return metrics


def _build_classes(paths: pl.EncoderPaths, join: pd.DataFrame,
                   mode: BuildMode) -> tuple[list[dict], list[dict], dict]:
    _log("building equivalence classes")
    classes = pl.equivalence_classes(join, paths.vocab_path)
    variances = [
        pl.variance_decomposition(classes, join, min_n=floor)
        for floor in (0, 200, 800)
    ]
    emb_check = compute_embedding_identity(classes, join,
                                           limit=mode.pick(20, 200))
    if not mode.smoke:
        write_json(paths.out_dir / "equivalence_classes.json", classes, indent=1)
    return classes, variances, emb_check


def _build_manifold(paths: pl.EncoderPaths, join: pd.DataFrame, mode: BuildMode) -> dict:
    _log("computing manifold distances")
    manifold = compute_manifold_stats(paths, join)
    if not mode.smoke:
        np.save(paths.out_dir / "manifold_distance.npy", manifold["distances"])
    return manifold


def _run_placebo(inputs: PlaceboInputs, probe_sets: list, mode: BuildMode) -> dict:
    _log("running the placebo null")
    fidelity_w = next(p for p in probe_sets if p.key == "fidelity_w")
    placebo = compute_placebo_null(
        inputs, fidelity_w.probes["play_score"],
        sample=PlaceboSample(n_sample=mode.pick(40, 400), batch_size=mode.pick(16, 64)),
    )
    placebo["label_sd"] = float(
        pd.to_numeric(inputs.join["shrunk_play_score"], errors="coerce").std()
    )
    return placebo


def _print_smoke(classes: list[dict], variances: list[dict], placebo: dict) -> None:
    _log("smoke run complete (no report written)")
    print(json.dumps({
        "classes": len(classes),
        "variances": variances,
        "placebo": placebo["edits"],
    }, indent=1))


def _write_report(build: Build, paths: pl.EncoderPaths, training_log: Path) -> None:
    checkpoint, _ = paths.encoder()
    report = "\n\n".join([
        "# Encoder probes — Tier 0 build report",
        f"Checkpoint: `{checkpoint.name}`  \n"
        f"Labels: `{paths.winnability_labels}`  \n"
        f"Cards: `{paths.cards_path}`  \n"
        f"Generated: {time.strftime('%Y-%m-%d %H:%M')}",
        section_join(build.join, build.labels, paths.unjoined),
        section_split(pl.reconstruct_split(build.labels), build.join, training_log),
        build.bitexact,
        section_probes(build.metrics),
        section_classes(build.classes, build.variances, build.emb_check),
        section_manifold(build.manifold),
        section_placebo(build.placebo),
        section_external(build.join),
    ])
    report_path = paths.out_dir / REPORT_NAME
    report_path.write_text(report, encoding="utf-8")
    _log(f"wrote {report_path}")


def main(argv: list[str] | None = None) -> int | None:
    args = _parse_args(argv)
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> int:
    paths = pl.EncoderPaths.from_args(args)
    utf8_console()
    mode = BuildMode(smoke=args.smoke)
    labels, join = _build_join(args, paths)
    _log("loading embedding matrix")
    embeddings = pl.load_embedding_matrix(list(join["name"]), join)
    runner, bitexact = _check_encoder(paths, join, mode)
    probe_sets = _fit_probe_sets(paths, join, embeddings, mode)
    metrics = _probe_metrics(paths, probe_sets, mode)
    classes, variances, emb_check = _build_classes(paths, join, mode)
    manifold = _build_manifold(paths, join, mode)
    placebo = _run_placebo(PlaceboInputs(paths, runner, join), probe_sets, mode)
    if mode.smoke:
        _print_smoke(classes, variances, placebo)
        return 0
    _write_report(Build(labels=labels, join=join, bitexact=bitexact, metrics=metrics,
                        classes=classes, variances=variances, emb_check=emb_check,
                        manifold=manifold, placebo=placebo), paths, args.training_log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
