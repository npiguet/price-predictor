"""Collect a gen-3 training run's figures into the CSVs beside the gen-3 record.

    python scripts/effect_gen3_report/build_run_data.py RUN_DIR --checkpoint PT [--epoch-dir NAME]
    python scripts/effect_gen3_report/build_run_data.py RUN_DIR --log-only

Reads, for the training run ``models/effects/gen3/effect-model/<run>``:

- its ``console.log``: every epoch's summary (losses, gate F1, zone accuracy,
  the control score's components per stratum, the deviance by head) and the
  card-disjoint loss of each output field;
- its checkpoints (``*.pt`` and ``epochs/*.pt``): the size of the token
  embedding's change since the first checkpoint and of the relation tables;
- the reports run ``output/effects/gen3/reports/<run>/<epoch-dir>/evaluation``:
  the reporting half's items and gate 2's keywords;
- the cache run ``output/effects/gen3/cache/<run>/<epoch-dir>``: the variance
  of ``e`` over the unique ability texts, by principal component;
- the relation tables of the checkpoint the epoch directory holds, per type;
- the same reports run's relation ablation and anthem probe, and the relation-size
  probe of every epoch it probed.

Every file has a ``run`` column; rows of other runs already in a file are kept,
so each run is added once. Writes into
``experiments/2026-10-30-effect-model-gen3/data/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.paths import REPO  # noqa: E402

DATA = REPO / "experiments" / "2026-10-30-effect-model-gen3" / "data"
STRATA = ("card-disjoint", "game-disjoint")
COMPONENTS = ("probes", "grids", "rule_tests", "deviance", "score")
HEADS = ("per_entity", "verdict", "created_objects")
_NUMBER = r"-?(?:[\d.]+|nan|inf)"
_TIME = r"(\d\d:\d\d:\d\d) "


def write_rows(name: str, run: str, rows: list[dict]) -> None:
    """Replace ``run``'s rows in ``name`` with ``rows``, keeping every other run's."""
    path = DATA / name
    kept = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as handle:
            kept = [row for row in csv.DictReader(handle) if row["run"] != run]
    rows = [{"run": run, **row} for row in rows]
    columns = list(dict.fromkeys(key for row in [*kept, *rows] for key in row))
    DATA.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows([*kept, *rows])
    print(f"wrote {path.relative_to(REPO)}: {len(rows)} rows for {run}")


# ── the training log ──────────────────────────────────────────────────────

_EPOCH = re.compile(
    rf"{_TIME}epoch (\d+) \| train ({_NUMBER}) \| card-disjoint ({_NUMBER}) \| "
    rf"game-disjoint ({_NUMBER}) \| (?:gate|affected) F1 ({_NUMBER}) \| zone acc ({_NUMBER}) \| "
    rf"deviance ({_NUMBER})")
_CONTROL = re.compile(rf"epoch (\d+) \| card-disjoint probes .* \| control ({_NUMBER}) \| "
                      rf"best ({_NUMBER})")
_STRATUM = re.compile(rf"(card-disjoint|game-disjoint) probes ({_NUMBER}) grids ({_NUMBER}) "
                      rf"rule_tests ({_NUMBER}) deviance ({_NUMBER}) score ({_NUMBER})")
_BY_HEAD = re.compile(r"epoch (\d+) \| deviance by head: (.*)")
_HEAD = re.compile(rf"(\w+) ({_NUMBER}) \(\d+\)")
_FIELD = re.compile(rf"(\w+) ({_NUMBER}) \((-?\d+)%\)")


def _control(line: str, row: dict) -> None:
    for stratum, *values in _STRATUM.findall(line):
        for component, value in zip(COMPONENTS, values):
            row[f"{stratum}_{component}"] = float(value)
    match = _CONTROL.search(line)
    row["control"], row["best"] = float(match[2]), float(match[3])


def _by_head(text: str, row: dict) -> None:
    for stratum, part in zip(STRATA, text.split(" | ")):
        for head, value in _HEAD.findall(part):
            row[f"{stratum}_deviance_{head}"] = float(value)


def training_log(log: Path) -> tuple[list[dict], list[dict]]:
    """Each epoch's summary, and each output field's card-disjoint loss per epoch.

    A resumed run logs an epoch again after its last checkpoint; the later
    lines are the ones the kept weights produced, so they replace the earlier.
    """
    epochs: dict[int, dict] = {}
    fields: dict[int, list[dict]] = {}
    current = None
    for line in open(log, encoding="utf-8", errors="replace"):
        if (match := _EPOCH.match(line)):
            current = int(match[2])
            epochs[current] = {"epoch": current, "logged": match[1], **dict(zip(
                ("train_loss", "card-disjoint_loss", "game-disjoint_loss", "gate_f1",
                 "zone_accuracy", "mean_deviance"), map(float, match.groups()[2:])))}
        elif current is not None and line.startswith("  fields:") and "%" in line:
            fields[current] = [
                {"epoch": current, "field": name, "loss": float(loss),
                 "explained_pct": float(pct)}
                for name, loss, pct in _FIELD.findall(line)]
            epochs[current]["card-disjoint_field_terms"] = round(
                sum(1 - row["explained_pct"] / 100 for row in fields[current]), 3)
            current = None
        elif (match := _CONTROL.search(line)) and int(match[1]) in epochs:
            _control(line, epochs[int(match[1])])
        elif (match := _BY_HEAD.search(line)) and int(match[1]) in epochs:
            _by_head(match[2], epochs[int(match[1])])
    return ([epochs[e] for e in sorted(epochs)],
            [row for e in sorted(fields) for row in fields[e]])


# ── the checkpoints ───────────────────────────────────────────────────────

def checkpoint_tables(run_dir: Path) -> list[dict]:
    """Per checkpoint: the token table's median row change since the first
    checkpoint, relative to the row's length, and the relation tables' size."""
    import torch

    paths = sorted(run_dir.glob("2026*.pt")) + sorted(
        run_dir.glob("epochs/epoch-*.pt"), key=lambda p: int(p.stem.split("-")[1]))
    first = None
    rows: dict[int, dict] = {}
    for path in paths:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        tokens = checkpoint["encoder_state_dict"]["token_embedding.weight"].float()
        first = tokens if first is None else first
        change = (tokens - first).norm(dim=1) / first.norm(dim=1)
        predictor = checkpoint["predictor_state_dict"]
        layers = sorted({k.split(".")[2] for k in predictor if k.endswith("rel_k")})
        # An epoch kept as a best checkpoint and again under epochs/ is one row.
        rows[checkpoint.get("epoch")] = {
            "epoch": checkpoint.get("epoch"),
            "token_change_median": round(float(change.median()), 4),
            "tokens_unchanged": int((change == 0).sum()),
            "relation_k_size": round(float(np.mean([
                predictor[f"trunk.layers.{n}.rel_k"].float().norm() for n in layers])), 3),
            "relation_v_size": round(float(np.mean([
                predictor[f"trunk.layers.{n}.rel_v"].float().norm() for n in layers])), 3),
        }
    return [rows[epoch] for epoch in sorted(rows)]


def relation_types(checkpoint_path: Path) -> list[dict]:
    """Per relation type, its key and value vectors' length against a typical
    slot key's and value's, averaged over layers and heads."""
    import torch

    from effects.domain.relation_types import RELATION_TYPES

    predictor = torch.load(checkpoint_path, map_location="cpu",
                           weights_only=False)["predictor_state_dict"]
    layers = sorted({k.split(".")[2] for k in predictor if k.endswith("rel_k")})
    key_ratio, value_ratio = [], []
    for layer in layers:
        prefix = f"trunk.layers.{layer}."
        weights = predictor[prefix + "self_attn.in_proj_weight"].float()
        gain = predictor[prefix + "norm1.weight"].float()
        width = weights.shape[1]
        heads = predictor[prefix + "rel_k"].shape[0]
        head_width = width // heads
        for table, block, out in (("rel_k", 1, key_ratio), ("rel_v", 2, value_ratio)):
            projection = weights[block * width:(block + 1) * width] * gain
            typical = np.mean([projection[h * head_width:(h + 1) * head_width].norm().item()
                               for h in range(heads)])
            out.append(predictor[prefix + table].float().norm(dim=-1).mean(0).numpy() / typical)
    keys, values = np.mean(key_ratio, axis=0), np.mean(value_ratio, axis=0)
    return [{"relation": name, "key_vs_slot_key": round(float(k), 3),
             "value_vs_slot_value": round(float(v), 3)}
            for name, k, v in zip(RELATION_TYPES, keys, values)]


# ── the ability cache ─────────────────────────────────────────────────────

def e_variance(cache_dir: Path) -> list[dict]:
    """The share of ``e``'s variance along each principal component, over one
    vector per distinct ability text of the real cards and tokens (identical
    texts encode identically); the altered cards' texts are left out, as gen-2's
    figures had none."""
    from effects.infrastructure.ability_cache_store import AbilityCacheStore

    real = {(cache_dir / tree).resolve() for tree in ("cardsfolder", "tokenscripts")}
    matrices = [m for path, m in AbilityCacheStore(cache_dir).iter_matrices()
                if len(m) and real & set(Path(path).resolve().parents)]
    unique = np.unique(np.round(np.concatenate(matrices).astype(np.float64), 4), axis=0)
    spread = np.linalg.svd(unique - unique.mean(0), compute_uv=False) ** 2
    share = spread / spread.sum()
    return [{"component": i + 1, "variance_share": round(float(s), 6),
             "texts": len(unique)} for i, s in enumerate(share)]


# ── the evaluation report ─────────────────────────────────────────────────

_SECTION = re.compile(r"\[----\] (?:reporting-half|rule-tests) (card-disjoint|game-disjoint)"
                      r"(?: reporting)?(?: (probes|grids|deviance))?:")
_ITEM = re.compile(rf"([\w./:-]+)=\+?({_NUMBER})")
_KEYWORD = re.compile(r"^\s{4}(\w+)\s+(pass|→ probe)\s+n=(\d+)\s+(.*)$")
_SHARE = re.compile(r"^\s+moves: share (-?[\d.]+)")


def evaluation(log: Path) -> tuple[list[dict], list[dict]]:
    """The reporting half's items per stratum and component, and gate 2's keywords."""
    lines = open(log, encoding="utf-8", errors="replace").read().splitlines()
    items, keywords = [], []
    for i, line in enumerate(lines):
        if (match := _SECTION.match(line)) and i + 1 < len(lines):
            component = match[2] or ("rule_tests" if "rule-tests" in line else "summary")
            items += [{"stratum": match[1], "component": component, "item": name,
                       "value": float(value)} for name, value in _ITEM.findall(lines[i + 1])]
        elif (match := _KEYWORD.match(line)):
            agreement = re.search(r"direction agreement ([\d.]+)%", match[4])
            share = _SHARE.match(lines[i + 1]) if i + 1 < len(lines) else None
            keywords.append({
                "keyword": match[1], "verdict": "pass" if match[2] == "pass" else "probe",
                "records": int(match[3]),
                "direction_agreement": float(agreement[1]) / 100 if agreement else "",
                "under_sampled": "under-sampled" in match[4],
                "share_of_move": float(share[1]) if share else ""})
    return items, keywords


def embedding_probes(report: Path) -> list[dict]:
    """The linear probes' score of each script target from the full ``e``."""
    import pandas as pd

    table = pd.read_csv(report / "embedding-probes" / "probes_script.csv")
    return [{"target": row.target, "metric": row.metric, "score": round(float(row.full), 4)}
            for row in table.itertuples()]


def surface_agreement(report: Path) -> list[dict]:
    """The prose-against-script-reading summary rows, recomputed from the pairs."""
    import pandas as pd
    from effect_embedding_probes.surface_agreement import summary

    pairs = pd.read_csv(report / "surface-agreement" / "surface_agreement.csv")
    return [{key: (round(value, 4) if isinstance(value, float) else value)
             for key, value in row.items()} for row in summary(pairs).to_dict("records")]


def surface_agreement_by_api(report: Path, minimum: int = 300) -> list[dict]:
    """The prose-against-script-reading measures per API type with at least
    ``minimum`` pairs."""
    import pandas as pd

    pairs = pd.read_csv(report / "surface-agreement" / "surface_agreement.csv")
    table = pairs.groupby("api").agg(pairs=("own_rank", "size"),
                                     cosine_own=("cosine_own", "mean"),
                                     own_rank_median=("own_rank", "median"))
    table = table[table.pairs >= minimum].sort_values("cosine_own").round(4)
    return table.reset_index().to_dict("records")


_GEN3_PROBE = re.compile(r"^\| ([\w-]+/\w+) \| ([^|]+?) \| (\d+) \| ([\d.]+) \|$")


def gen3_probes(report: Path) -> list[dict]:
    """The knowledge probes' gen-3 probes (conditions, anthem, target legality)."""
    text = (report / "knowledge-probes" / "halves.md").read_text(encoding="utf-8")
    section = text.split("## Gen-3 probes", 1)[1]
    return [{"half": m[1], "probe": m[2], "records": int(m[3]), "auc": float(m[4])}
            for line in section.splitlines() if (m := _GEN3_PROBE.match(line))]



_ANTHEM_RUN = "scripts/effect_knowledge_probes/anthem.py"
_ANTHEM_COUNTS = {
    "records": re.compile(r"(\d+) records"),
    "reached": re.compile(r"(\d+) creatures it reached"),
    "rule kills": re.compile(r"(\d+) of which the rule kills"),
    "toughness fell": re.compile(r"\((\d+) creatures in all lose toughness\)"),
    "unreached": re.compile(r"(\d+) (?:creatures it did not reach|it did not)"),
}


def _anthem_counts(line: str, scenario: str) -> list[dict]:
    """A scenario line's counts, under the variant ``all``."""
    return [{"scenario": scenario, "relations": "all", "measure": name, "value": int(match[1])}
            for name, pattern in _ANTHEM_COUNTS.items() if (match := pattern.search(line))]


def _is_table_row(line: str) -> bool:
    return line.startswith("| ") and not line.startswith("|---")


class _AnthemLog:
    """The anthem probe's console output read line by line: the scenario it is
    in, its table's columns and the rows read so far."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.scenario: str | None = None
        self.columns: list[str] = []

    def read(self, line: str) -> None:
        if line.startswith("the anthem "):
            self.scenario = "destroyed" if line.startswith("the anthem destroyed") else "leaves"
            self.rows += _anthem_counts(line, self.scenario)
        elif line.startswith("| relations |"):
            self.columns = [cell.strip() for cell in line.strip("|").split("|")][1:]
        elif _is_table_row(line) and self.columns:
            self._read_table_row(line)

    def _read_table_row(self, line: str) -> None:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        self.rows += [{"scenario": self.scenario, "relations": cells[0], "measure": measure,
                       "value": float(value)}
                      for measure, value in zip(self.columns, cells[1:]) if value != "nan"]


def anthem(report: Path) -> list[dict]:
    """The anthem probe's last run: one row per scenario (the anthem destroyed
    in an edited board, or leaving in the record itself), relation variant
    and measure, its counts under the variant ``all``."""
    lines = (report / "anthem" / "console.log").read_text(encoding="utf-8").splitlines()
    start = max(i for i, line in enumerate(lines) if _ANTHEM_RUN in line)
    log = _AnthemLog()
    for line in lines[start:]:
        log.read(line)
    return log.rows


def relation_size(reports_run: Path) -> list[dict]:
    """The relation-size probe of every probed epoch of the reports run: per
    epoch, layer and measure, how large the relations are beside the slots."""
    rows = []
    for table in sorted(reports_run.glob("*/relation-size/relation_size.csv")):
        with open(table, newline="", encoding="utf-8") as handle:
            rows += [{"epoch": int(row["epoch"]), "layer": int(row["layer"]),
                      "measure": row["measure"], "value": float(row["value"])}
                     for row in csv.DictReader(handle)]
    return sorted(rows, key=lambda row: (row["epoch"], row["layer"]))


def relation_ablation(report: Path) -> list[dict]:
    """The relation ablation's items and summaries, one row per variant,
    stratum, component and item."""
    with open(report / "relation-ablation" / "relation_ablation.csv", newline="",
              encoding="utf-8") as handle:
        return [{**row, "value": round(float(row["value"]), 6)}
                for row in csv.DictReader(handle)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("training_run", type=Path)
    parser.add_argument("--epoch-dir", default="kept-epoch",
                        help="the probed checkpoint's directory in the reports and cache runs")
    parser.add_argument("--checkpoint", type=Path,
                        help="the checkpoint the epoch directory holds; required "
                             "unless --log-only")
    parser.add_argument("--log-only", action="store_true",
                        help="write only what the console log holds (training-epochs.csv "
                             "and training-fields.csv), for a run with no reports yet")
    args = parser.parse_args()
    if not args.log_only and args.checkpoint is None:
        parser.error("--checkpoint is required unless --log-only")
    run = args.training_run.name
    epochs, fields = training_log(args.training_run / "console.log")
    write_rows("training-epochs.csv", run, epochs)
    write_rows("training-fields.csv", run, fields)
    if args.log_only:
        return
    write_rows("checkpoint-tables.csv", run, checkpoint_tables(args.training_run))
    write_rows("relation-types.csv", run, relation_types(args.checkpoint))
    gen3 = REPO / "output" / "effects" / "gen3"
    write_rows("e-variance.csv", run, e_variance(gen3 / "cache" / run / args.epoch_dir))
    items, keywords = evaluation(
        gen3 / "reports" / run / args.epoch_dir / "evaluation" / "console.log")
    write_rows("reporting-items.csv", run, items)
    write_rows("gate2.csv", run, keywords)
    report = gen3 / "reports" / run / args.epoch_dir
    write_rows("embedding-probes.csv", run, embedding_probes(report))
    write_rows("surface-agreement.csv", run, surface_agreement(report))
    write_rows("surface-agreement-api.csv", run, surface_agreement_by_api(report))
    write_rows("gen3-probes.csv", run, gen3_probes(report))
    write_rows("relation-ablation.csv", run, relation_ablation(report))
    write_rows("anthem.csv", run, anthem(report))
    write_rows("relation-size.csv", run, relation_size(gen3 / "reports" / run))
    sources_path = DATA / "sources.json"
    sources = json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.exists() else {}
    sources[run] = {"checkpoint": args.checkpoint.as_posix(), "epoch_dir": args.epoch_dir}
    sources_path.write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
