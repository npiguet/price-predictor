"""Set knowledge-probe scorecards side by side and rank the checkpoints (FR-087).

    python scripts/effect_knowledge_probes/compare.py SCORECARD [SCORECARD ...] [--output PATH]

One table per family: a row per target, stratum (and half) and rung, a column
per checkpoint and probe type. Below it, the arms ranked on rung 1 minus rung
1w per probe type and per score — AUC for yes/no targets, R² for amounts, never
averaged together — the comparison that does not depend on each arm's own
rung 3, so a weaker head cannot buy a larger share. Then, per stratum and half
of the selection set, the arms ranked on what the scorecard reports there:
the rung-3 AUC of the yes/no probe types and the R² of the amount ones, each
averaged apart, the grids' and the rule tests' mean scores. Scorecards read
against different selection sets are compared anyway, with a warning: their
numbers describe different items.

Nothing here does work at import time.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Run by path: put scripts/ on the path so the suite imports as a package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.markdown import md_table, utf8_console  # noqa: E402

from effect_knowledge_probes.common import fmt  # noqa: E402
from effect_knowledge_probes.ladder import HEAD_SCORE  # noqa: E402
from effect_knowledge_probes.scorecard import Scorecard  # noqa: E402
from effect_knowledge_probes.vocabulary import (  # noqa: E402
    PROBE_TYPES,
    Rung,
    Scope,
    TargetKind,
)
from price_predictor.infrastructure.run_manifest import ScriptRun, run_script  # noqa: E402

#: The score each target kind is read by, which names its ranking.
METRICS = {TargetKind.BINARY: "AUC", TargetKind.AMOUNT: "R²"}


def load(paths: list[Path]) -> list[Scorecard]:
    return [Scorecard.from_json(json.loads(Path(p).read_text(encoding="utf-8")))
            for p in paths]


def digest_warning(cards: list[Scorecard]) -> str | None:
    digests = {card.selection_set_digest for card in cards}
    if len(digests) > 1:
        return ("WARNING: the scorecards record different selection-set digests "
                f"({', '.join(sorted(str(d)[:12] for d in digests))}); their "
                "numbers are over different items and compare by direction only.")
    return None


def _entry_cells(family: str, target: str, entry: dict):
    for stratum, result in entry.get("strata", {}).items():
        for rung, scores in result.get("rungs", {}).items():
            for probe_type, value in scores.items():
                yield (family, target, stratum, rung, probe_type), value


def _cells(card: Scorecard):
    """``(family, target, stratum, rung, probe_type) -> score`` of one card."""
    for family, body in card.families.items():
        for target, entry in body.get("targets", {}).items():
            yield from _entry_cells(family, target, entry)


def _board_dependent(entry: dict, kind: str) -> bool:
    return entry.get("scope") in (Scope.ACT, Scope.ENTITY) and entry.get("kind") == kind


def _comparable(one, width) -> bool:
    if one is None or width is None:
        return False
    return not (math.isnan(one) or math.isnan(width))


def _stratum_gains(entry: dict, probe_type: str):
    """Rung 1 − rung 1w of each stratum of ``entry`` where both are real numbers."""
    for result in entry.get("strata", {}).values():
        rungs = result.get("rungs", {})
        one = rungs.get(Rung.E, {}).get(probe_type)
        width = rungs.get(Rung.WIDTH, {}).get(probe_type)
        if _comparable(one, width):
            yield one - width


def width_gain(card: Scorecard, probe_type: str, kind: str) -> float:
    """Mean of rung 1 − rung 1w over the card's board-dependent ``kind`` results.

    One kind at a time: a gain in AUC and a gain in R² are not on one scale.
    """
    gains = []
    for body in card.families.values():
        for entry in body.get("targets", {}).values():
            if _board_dependent(entry, kind):
                gains.extend(_stratum_gains(entry, probe_type))
    return sum(gains) / len(gains) if gains else float("nan")


def ranking(cards: list[Scorecard]) -> dict[str, list[tuple[str, float]]]:
    """Per probe type and score (``mlp AUC``, ``linear R²``), the checkpoints
    from largest width gain to smallest."""
    out = {}
    for probe_type in PROBE_TYPES:
        for kind, metric in METRICS.items():
            scored = [(card.checkpoint or f"#{i}", width_gain(card, probe_type, kind))
                      for i, card in enumerate(cards)]
            out[f"{probe_type} {metric}"] = sorted(
                scored, key=lambda kv: -kv[1] if not math.isnan(kv[1]) else math.inf)
    return out


def _probe_scored(item: dict, kind: str) -> bool:
    if item.get("kind") != kind or item.get("score") is None:
        return False
    return not math.isnan(item["score"])


def _mean_probe_score(body: dict, kind: str) -> float | None:
    values = [item["score"] for item in body.get("probes", {}).values()
              if _probe_scored(item, kind)]
    return sum(values) / len(values) if values else None


def _mean_grid_score(body: dict) -> float | None:
    """The grids as the control score weighs them: the damage, combat and
    evasion grids equally, each the mean of its variants (``grid_edits.grid_of``)."""
    from effects.domain.grid_edits import grid_of
    from effects.domain.score_scales import grouped_mean

    grids = {name: item["score"] for name, item in body.get("grids", {}).items()
             if not math.isnan(item["score"])}
    return grouped_mean(grids, grid_of) if grids else None


def _one_half_scores(where: str, body: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for kind, metric in METRICS.items():
        mean = _mean_probe_score(body, kind)
        if mean is not None:
            out[f"{where} probes {metric}"] = mean
    grids = _mean_grid_score(body)
    if grids is not None:
        out[f"{where} grids"] = grids
    component = (body.get("rule_tests") or {}).get("component")
    if component is not None and not math.isnan(component):
        out[f"{where} rule tests"] = component
    return out


def half_scores(card: Scorecard) -> dict[str, float]:
    """``"<stratum>/<half> <score>" -> value`` of one card: the mean rung-3
    AUC of its yes/no probe types and the mean R² of its amount ones, apart,
    and the grids' and rule tests' mean scores."""
    out: dict[str, float] = {}
    for stratum, by_half in card.halves.items():
        for half, body in by_half.items():
            out.update(_one_half_scores(f"{stratum}/{half}", body))
    return out


def half_ranking(cards: list[Scorecard]) -> dict[str, list[tuple[str, float]]]:
    """Per stratum, half and score, the checkpoints from best to worst."""
    scores = [half_scores(card) for card in cards]
    out = {}
    for name in sorted({key for found in scores for key in found}):
        scored = [(card.checkpoint or f"#{i}", found.get(name, math.nan))
                  for i, (card, found) in enumerate(zip(cards, scores))]
        out[name] = sorted(scored, key=lambda kv: -kv[1] if not math.isnan(kv[1]) else math.inf)
    return out


def _gather_tables(cards: list[Scorecard]) -> dict[str, dict[tuple, dict[int, float]]]:
    tables: dict[str, dict[tuple, dict[int, float]]] = {}
    for column, card in enumerate(cards):
        for (family, target, stratum, rung, probe_type), value in _cells(card):
            tables.setdefault(family, {}).setdefault(
                (target, stratum, rung), {})[(column, probe_type)] = value
    return tables


def _family_lines(family: str, table: dict, names: list[str], n_cards: int) -> list[str]:
    header = ["target", "stratum", "rung"] + [
        f"{name} {probe_type}" for name in names for probe_type in (*PROBE_TYPES, HEAD_SCORE)
    ]
    rows = [[target, stratum, rung] + [
                fmt(values.get((column, probe_type)))
                for column in range(n_cards)
                for probe_type in (*PROBE_TYPES, HEAD_SCORE)]
            for (target, stratum, rung), values in sorted(table.items())]
    return [f"## {family}", "", md_table(header, rows, "lll" + "r" * (len(header) - 3)), ""]


def _ranking_lines(cards: list[Scorecard]) -> list[str]:
    lines = ["## Ranking on rung 1 − rung 1w", ""]
    for probe_type, ranked in ranking(cards).items():
        lines.append(f"- {probe_type}: " + ", ".join(
            f"{Path(name).parent.name or name} ({fmt(gain)})" for name, gain in ranked))
    return lines


def _half_lines(cards: list[Scorecard]) -> list[str]:
    by_half = half_ranking(cards)
    if not by_half:
        return []
    lines = ["", "## Ranking per stratum and half", ""]
    for name, ranked in by_half.items():
        lines.append(f"- {name}: " + ", ".join(
            f"{Path(card).parent.name or card} ({fmt(value)})" for card, value in ranked))
    return lines


def render(cards: list[Scorecard]) -> str:
    names = [Path(card.checkpoint or f"#{i}").parent.name or card.checkpoint
             for i, card in enumerate(cards)]
    lines = ["# Knowledge-probe comparison", ""]
    warning = digest_warning(cards)
    if warning:
        lines += [warning, ""]
    tables = _gather_tables(cards)
    for family in sorted(tables):
        lines += _family_lines(family, tables[family], names, len(cards))
    lines += _ranking_lines(cards)
    lines += _half_lines(cards)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scorecards", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    return run_script(
        args.output.parent if args.output else None, lambda: _run(args),
        ScriptRun(script=__file__, argv=argv, inputs=args.scorecards),
    )


def _run(args: argparse.Namespace) -> int:
    cards = load(args.scorecards)
    warning = digest_warning(cards)
    if warning:
        print(warning, file=sys.stderr)
    text = render(cards)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        utf8_console()
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
