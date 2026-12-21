"""Collect the rules map's rerun against the gen-3 model into CSVs beside the gen-3 record.

    python scripts/effect_gen3_report/build_heads_data.py [--findings WORKFLOW_RESULT_JSON]

Reads ``rules/heads/`` and ``rules/gen3-fields.json`` and writes, under
``experiments/2026-10-30-effect-model-gen3/data/``:

- ``heads-verdicts.csv``: rules per output verdict and input completeness, the
  rules learnable by the map against gen-2's model (:data:`GEN2_LEARNABLE`, the
  count the registry recorded before the rerun) and the rules learnable now;
- ``heads-gaps.csv``: one row per name a heads line gives for what keeps a rule
  from being learnable and that no gen-3 field covers, with its role, the
  registry's reason (or the gen-3 field it maps to, built narrower than the
  rule needs), and the rules that name it;
- ``heads-findings.csv``: the second pass's findings and the Opus settlement of
  each, transcribed from the heads workflow's result (``--findings``, the
  ``result`` member of the workflow's output). Without ``--findings`` the
  committed file is kept as it is: the workflow's output is not kept anywhere
  else.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.paths import REPO  # noqa: E402
from rules_catalogue_parts.gen3_registry import gen3_registry  # noqa: E402
from rules_catalogue_parts.ordering import rule_sort_key  # noqa: E402
from rules_catalogue_parts.vocabulary import OUTPUT_TAGS  # noqa: E402

OUT = REPO / "experiments" / "2026-10-30-effect-model-gen3" / "data"
RULES = REPO / "rules"
#: The learnable count of the map against gen-2's model, before the rerun.
GEN2_LEARNABLE = 505


def _write(name: str, header: list[str], rows: list[list]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"wrote {name}: {len(rows)} rows")


def _heads_rows() -> list[dict]:
    return [json.loads(line) for path in sorted((RULES / "heads").glob("*.jsonl"))
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _learnable(row: dict) -> bool:
    return row["output"] == "trained" and row["input"] == "complete"


def write_verdicts(rows: list[dict]) -> None:
    counts = Counter((r["output"], r["input"]) for r in rows)
    out = [[output, inp, n] for (output, inp), n in sorted(counts.items())]
    out += [["learnable, gen-2 map", "", GEN2_LEARNABLE],
            ["learnable, gen-3 rerun", "", sum(map(_learnable, rows))],
            ["all rules", "", len(rows)]]
    _write("heads-verdicts.csv", ["output", "input", "rules"], out)


def _dropped_reasons() -> dict[str, str]:
    reg = json.loads((RULES / "gen3-fields.json").read_text(encoding="utf-8"))
    return {name: group["reason"] for group in reg["dropped"] for name in group["names"]}


def _gap_reason(name: str, role: str, lookup: dict, reasons: dict[str, str]) -> str | None:
    """Why a named gap keeps its rule unlearnable, or None for a name that does not.

    A dropped name gives the registry's reason. A name the registry maps to a
    gen-3 field names a field built narrower than the rule needs, since gen-3's
    fields are all built and the rule still lists it.
    """
    target = lookup[role].get(name)
    if target is None:
        return reasons.get(name, "")
    if target == "covered":
        return None
    return f"maps to {target}, built narrower than this rule needs"


def _keeps_unlearnable(row: dict, reason: str | None) -> bool:
    """Whether a name with ``reason`` counts as a gap of ``row``: a name that
    keeps nothing unlearnable does not, nor one without a reason on a
    learnable rule."""
    if reason is None:
        return False
    return bool(reason) or not _learnable(row)


def _named_gaps(row: dict, lookup: dict, reasons: dict[str, str]):
    """``(role, name, reason)`` for each name ``row`` gives that keeps it
    unlearnable: a learnable rule keeps only the names with a reason."""
    named = [("input", n) for n in row["inputs_missing"]]
    named += [("output", o) for o in row["outputs"] if o.startswith(OUTPUT_TAGS)]
    for role, name in named:
        reason = _gap_reason(name, role, lookup, reasons)
        if _keeps_unlearnable(row, reason):
            yield role, name, reason


def write_gaps(rows: list[dict]) -> None:
    """Every name that keeps a rule unlearnable, with the rules that name it."""
    _, _, lookup, _ = gen3_registry(RULES / "gen3-fields.json")
    reasons = _dropped_reasons()
    rules, roles, why, notes = defaultdict(set), defaultdict(set), {}, {}
    for row in rows:
        for role, name, reason in _named_gaps(row, lookup, reasons):
            rules[name].add(row["id"])
            roles[name].add(role)
            why.setdefault(name, reason)
            notes.setdefault(name, f"{row['id']}: {row['note']}" if row["note"] else "")
    out = [[name, name.split(":", 1)[0], "/".join(sorted(roles[name])), why[name],
            len(ids), " ".join(sorted(ids, key=rule_sort_key)), notes[name]]
           for name, ids in sorted(rules.items(), key=lambda kv: (-len(kv[1]), kv[0]))]
    _write("heads-gaps.csv", ["name", "tag", "role", "reason", "rules", "rule_ids",
                              "example_note"], out)


def _paired(batch: dict) -> list[tuple[dict, dict | None]]:
    """Each finding with its settlement: same rule and kind first, else same kind."""
    pool = list(batch["settle"]["settlements"])
    pairs = []
    for finding in batch["findings"]:
        head, kind = finding["rule"].split()[0], finding["kind"]
        same_kind = [s for s in pool if s["kind"] == kind]
        pick = next((s for s in same_kind if s["rule"].split()[0] == head), None) or next(
            iter(same_kind), None)
        if pick:
            pool.remove(pick)
        pairs.append((finding, pick))
    return pairs


def write_findings(result_path: Path) -> None:
    raw = json.loads(result_path.read_text(encoding="utf-8"))
    result = raw.get("result", raw)
    result = json.loads(result) if isinstance(result, str) else result
    out = []
    for batch in result["settled"]:
        for finding, settled in _paired(batch):
            decision, summary = (settled["decision"], settled["summary"]) if settled else ("", "")
            out.append([finding["rule"], finding.get("unit", ""), finding["kind"],
                        finding.get("before", ""), finding.get("after", ""), finding["reason"],
                        decision, summary])
    _write("heads-findings.csv", ["rule", "unit", "kind", "before", "after", "verifier_reason",
                                  "decision", "settlement"], out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--findings", type=Path, help="the heads workflow's output JSON")
    args = parser.parse_args()
    rows = _heads_rows()
    write_verdicts(rows)
    write_gaps(rows)
    if args.findings:
        write_findings(args.findings)


if __name__ == "__main__":
    main()
