"""``validate --heads``: one unit's heads lines against its triage and the gen-3 ids,
and the rules no output learns because their only outcome is the game's end."""

from pathlib import Path

from .gen3_registry import GEN3_FIELDS_NAME, GEN3_KEYS, gen3_ids
from .ordering import rule_sort_key
from .reading import read_jsonl
from .triage import wanted_rules
from .vocabulary import (
    HEAD_OUTPUT_PREFIXES,
    HEAD_OUTPUTS,
    INPUT_STATUS,
    INPUT_TAGS,
    OUTPUT_STATUS,
    OUTPUT_TAGS,
)


def _names_existing_output(output):
    return output in HEAD_OUTPUTS or output.startswith(HEAD_OUTPUT_PREFIXES)


def _is_known_output(output):
    return output in HEAD_OUTPUTS or output.startswith(HEAD_OUTPUT_PREFIXES + OUTPUT_TAGS)


def _coverage_errors(rows, triage):
    """The rules that need a heads line and have none, and the lines of rules that need none."""
    seen = [r.get("id") for r in rows]
    errs = [f"{rid}: no heads line"
            for rid in sorted(wanted_rules(triage) - set(seen), key=rule_sort_key)]
    errs += [f"{rid}: heads line for a rule that needs none"
             for rid in sorted(set(seen) - wanted_rules(triage))]
    return errs


def _output_errors(rid, status, outputs):
    errs = []
    if status not in OUTPUT_STATUS:
        errs.append(f"{rid}: output {status!r}")
    if not outputs:
        errs.append(f"{rid}: no outputs named")
    errs += [f"{rid}: unknown output {o!r}" for o in outputs if not _is_known_output(o)]
    if status == "trained" and not any(_names_existing_output(o) for o in outputs):
        errs.append(f"{rid}: trained but names no existing output")
    return errs


def _input_errors(rid, row):
    errs = []
    if row.get("input") not in INPUT_STATUS:
        errs.append(f"{rid}: input {row.get('input')!r}")
    missing = row.get("inputs_missing") or []
    if (row.get("input") == "incomplete") != bool(missing):
        errs.append(f"{rid}: input {row.get('input')!r} disagrees with inputs_missing")
    errs += [f"{rid}: untagged missing input {i!r}"
             for i in missing if not i.startswith(INPUT_TAGS)]
    return errs


def _gen3_id_errors(rid, row, rules_dir):
    """What ``gen3-fields`` adds to a line: its keys, and that every id it names exists."""
    if not (rules_dir / GEN3_FIELDS_NAME).exists():
        return []
    if any(k not in row for k in GEN3_KEYS):
        return [f"{rid}: gen3 fields missing; run gen3-fields"]
    ids = gen3_ids(rules_dir)
    return [f"{rid}: unknown {k} id {i!r}"
            for k in ("gen3_inputs", "gen3_outputs", "gen3_fixes")
            for i in row[k] if i not in ids]


def _row_errors(row, rules_dir):
    rid = row.get("id")
    return [*_output_errors(rid, row.get("output"), row.get("outputs") or []),
            *_input_errors(rid, row),
            *_gen3_id_errors(rid, row, rules_dir)]


def validate_heads(rows, triage, rules_dir):
    errs = _coverage_errors(rows, triage)
    for r in rows:
        errs += _row_errors(r, rules_dir)
    return errs


#: The note a heads line carries when the rule's only outcome is the game's end, which
#: no output reads since game-ending records are not curated (the user's decision D13).
GAME_END_NOTE = "game-ending records are not curated (D13)"


def game_end_only_rules(rules_dir) -> list[str]:
    """The rules whose heads line carries :data:`GAME_END_NOTE`, in rule order."""
    rows = [row for path in sorted((Path(rules_dir) / "heads").glob("*.jsonl"))
            for row in read_jsonl(path)]
    return sorted((row["id"] for row in rows if GAME_END_NOTE in (row.get("note") or "")),
                  key=rule_sort_key)


def game_end_only_line(rules_dir) -> str:
    """``validate --heads``'s report of the rules no output learns for D13: a count to
    read, never an error."""
    rules = game_end_only_rules(rules_dir)
    return (f"{len(rules)} rules end only in the game's end and train nothing (D13): "
            f"{', '.join(rules)}")
