"""``directed-rules``: the rules enabled for directed forks, from gen-3's per-rule counts."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from effects.domain.altered_card_rounds import DEFAULT_STEER_FLOOR
from price_predictor.infrastructure.run_manifest import ScriptRun, run_script

from .directed_exclusions import ALWAYS_DIRECTED, NOT_DIRECTED, RARE_FIRES
from .ordering import rule_sort_key, rule_unit, unit_sort_key
from .reading import load_scenarios_by_rule

FIRES, DOES_NOT_FIRE = "fires", "does_not_fire"


class PolarityCounts(NamedTuple):
    """A rule's records of each polarity, over some sources of the counts."""

    fires: int
    does_not_fire: int


class ForkableVariant(NamedTuple):
    """A non-base scenario variant a directed fork may play: its scenario, label,
    polarity and board operation."""

    scenario_id: str
    label: str
    polarity: str
    operation: str


@dataclass(frozen=True)
class DirectedRule:
    """One rule ``directed_rules`` enables. ``counts`` are over every source but
    ``fork``, ``natural`` over ``DECIDING_SOURCES``, which decide ``lacking`` (each
    None where the counts cannot speak for the rule); ``by_counts`` is False for a
    rule listed only as one of ``ALWAYS_DIRECTED``; ``polarities`` are the counted
    polarities of the rule's registered scenario variants."""

    counts: PolarityCounts | None
    natural: PolarityCounts | None
    lacking: set
    variants: list
    by_counts: bool
    polarities: frozenset

    @property
    def why_listed(self):
        """``rare`` and ``fires-only``, sorted, for the polarities the counts lack."""
        return ", ".join(sorted(({"rare"} if FIRES in self.lacking else set())
                                | ({"fires-only"} if DOES_NOT_FIRE in self.lacking else set())))


def has_detector(scenario):
    """Whether the scenario's detector is a registered family: on gen-3
    records every such detector tags what its record kind carries."""
    from effects.domain.rule_detectors import families

    declaration = scenario.get("detector") or {}
    return declaration.get("family") in families()


#: The source of ``rule-counts`` no count here sums: a probe's, an
#: intervention's or a protection fork's record re-records a moment of its
#: live game, a combat once per probe.
FORK_SOURCE = "fork"
#: The sources the list is decided from: the natural records alone. A
#: directed fork's records (``aimed``) are the forks' own, so a rule whose
#: polarity only they show would read as covered, leave the list and stop the
#: forks that make them.
DECIDING_SOURCES = frozenset({"forge_ai", "random_player"})


def polarity_records(by_source, sources=None):
    """One polarity's records over ``sources``; every source but ``fork`` where None."""
    return sum(n for source, n in by_source.items() if _summed(source, sources))


def _summed(source, sources):
    return source != FORK_SOURCE if sources is None else source in sources


def rule_counts(counts, rule, scenarios, sources=None):
    """``(fires, does_not_fire)`` over ``sources`` (every source but ``fork``
    where None), or None where the counts cannot speak for the rule. The
    counts list only rules some record tagged, so a rule they omit has none
    of either when a detector of its tags records; one not countable,
    declared ``none``, or with no detector is not shown by them at all."""
    found = counts["rules"].get(rule)
    if found is not None:
        return PolarityCounts(polarity_records(found.get(FIRES, {}), sources),
                              polarity_records(found.get(DOES_NOT_FIRE, {}), sources))
    if rule in counts["not_countable"] or rule in counts["none"]:
        return None
    return PolarityCounts(0, 0) if any(has_detector(s) for s in scenarios) else None


def lacking_polarities(fires, does_not_fire):
    """The polarities the counts lack: `fires` on a rare rule, `does_not_fire` on a
    fires-only one."""
    return (({FIRES} if fires < RARE_FIRES else set())
            | ({DOES_NOT_FIRE} if does_not_fire == 0 else set()))


def forkable_variants(scenarios, lacking, registered):
    """The ``ForkableVariant`` of every non-base scenario variant classified into
    an operation and in ``registered`` (the labels the Java registry registers
    for the rule), those of a polarity the counts lack first."""
    found = [ForkableVariant(s["id"], v["label"], v["polarity"], v["operation"])
             for s in scenarios for v in s.get("variants", [])[1:]
             if isinstance(v.get("operation"), str) and v["label"] in registered]
    return sorted(found, key=lambda f: f.polarity not in lacking)


def registered_polarities(rules_dir):
    """``rule -> {variant label -> Polarity}`` of every registered rule: the
    collector's own definition of a rule's polarities (``forkable_polarities``)."""
    from effects.domain.directed_polarities import forkable_polarities
    from effects.infrastructure.rules_catalogue_io import (
        load_registered_scenario_variants,
        load_scenarios,
    )

    registered = load_registered_scenario_variants(rules_dir)
    return forkable_polarities(load_scenarios(rules_dir), list(registered), registered)


def counted_polarities(variants):
    """The polarities of a rule's registered scenario variants that are counted:
    the collector counts a rule's forks under these alone, never under ``other``."""
    from effects.domain.directed_polarities import COUNTED_POLARITIES

    return frozenset(str(p) for p in variants.values() if p in COUNTED_POLARITIES)


def directed_rules(counts, by_rule, polarities):
    """The rules FR-014b enables, in unit order: ``rule -> DirectedRule``, the
    argument ``polarities`` being ``registered_polarities``. A rule of
    ``NOT_DIRECTED`` or one no scenario variant is registered for is never listed."""
    out = {}
    for rule, scenarios in by_rule.items():
        if rule in NOT_DIRECTED or not polarities.get(rule):
            continue
        natural = rule_counts(counts, rule, scenarios, DECIDING_SOURCES)
        lacking = lacking_polarities(*natural) if natural is not None else set()
        by_counts = bool(lacking)
        if not by_counts and rule not in ALWAYS_DIRECTED:
            continue
        variants = forkable_variants(scenarios, lacking, polarities[rule])
        if variants:
            out[rule] = DirectedRule(rule_counts(counts, rule, scenarios), natural, lacking,
                                     variants, by_counts, counted_polarities(polarities[rule]))
    return dict(sorted(out.items(), key=lambda item: (unit_sort_key(rule_unit(item[0])),
                                                      rule_sort_key(item[0]))))


def melds_into(text, face):
    """Whether the card's own face (the text before ``ALTERNATE``) is the one
    whose script melds the pair into ``face``: since the meld halves both print
    the melded face, only the holder's front face names it."""
    return f"meld them into {face}" in text.partition("\nALTERNATE")[0]


def converted_card_of_face(cards_folder):
    """``face name -> converted card name`` over a converted tree: a scenario
    may name a back face (Ribbons, a meld result), which the coverage round
    knows only by the card's own ``name:``, its first. A face several files
    print (both meld halves print the melded face) maps to the file whose first
    face melds into it, else to the sorted-first path, never by listing order."""
    from price_predictor.domain.tokenizer import extract_card_name

    out, holder = {}, set()
    for path in sorted(cards_folder.rglob("*.txt"), key=lambda p: p.as_posix()):
        text = path.read_text(encoding="utf-8")
        card = extract_card_name(text)
        for line in text.splitlines():
            if not line.startswith("name:"):
                continue
            face = line[len("name:"):].strip()
            if face in holder:
                continue
            if melds_into(text, face):
                holder.add(face)
                out[face] = card
            else:
                out.setdefault(face, card)
        out[card] = card
    return out


def wording_cards(chosen, by_rule, card_of_face, excluded):
    """The cards of the scenarios of the rules enabled for their counts, as
    the converted lower-case names (FR-038a), less the cards no sealed pool
    deals (``excluded``, ``effects.domain.card_printings.ExcludedCards``),
    and the folded names no converted card carries."""
    from effects.domain.card_names import fold_card_name

    named = {fold_card_name(card) for rule, row in chosen.items() if row.by_counts
             for scenario in by_rule[rule] for card in scenario.get("cards", [])}
    unknown = sorted(name for name in named if name not in card_of_face)
    cards = {card_of_face.get(name, name) for name in named}
    return sorted(card for card in cards if not excluded.excludes(card)), unknown


#: The part of the counts ``directed_rules`` reads, checked in beside the list.
DIRECTED_COUNTS = "directed-fork-counts.json"


def decided_from(counts):
    """The members of a ``rule-counts`` file ``directed_rules`` reads: each
    rule's records by polarity and source, and the ids of the rules the
    counts cannot speak for (``not_countable``, ``none``)."""
    return {"rules": counts["rules"], "not_countable": sorted(counts["not_countable"]),
            "none": sorted(counts["none"])}


def write_decided_from(path, counts):
    """``decided_from(counts)`` as JSON, one rule a line."""
    kept = decided_from(counts)
    rules = ",\n".join(f"    {json.dumps(rule)}: {json.dumps(kept['rules'][rule], sort_keys=True)}"
                       for rule in sorted(kept["rules"], key=rule_sort_key))
    path.write_text("{\n"
                    f'  "not_countable": {json.dumps(kept["not_countable"])},\n'
                    f'  "none": {json.dumps(kept["none"])},\n'
                    f'  "rules": {{\n{rules}\n  }}\n'
                    "}\n", encoding="utf-8", newline="\n")


def directed_polarity_records(chosen):
    """``rule -> {polarity -> records}`` of each listed rule over the counted
    polarities its registered scenario variants have (the collector's), each
    polarity's records 0 for a rule the counts cannot speak for. A rule whose
    registered scenario variants are all polarity ``other`` has no polarity to
    fill and no entry:
    ``match-outcomes`` gives it the run's ``--directed-fork-probability``, as
    ``collect-altered-cards`` does."""
    out = {}
    for rule, row in chosen.items():
        by_polarity = dict(zip((FIRES, DOES_NOT_FIRE), row.counts or (0, 0), strict=True))
        if row.polarities:
            out[rule] = {polarity: by_polarity[polarity] for polarity in sorted(row.polarities)}
    return out


def probabilities_document(chosen, count):
    """The file ``match-outcomes --directed-fork-probabilities`` reads: the
    records a polarity needs and each listed rule's records per polarity, from which
    it computes each rule's probability at start and as its workers keep
    forks (``sealed.infrastructure.directed_fork_probabilities_file``, its one
    reader)."""
    return {"count_per_polarity": count, "rules": directed_polarity_records(chosen)}


def _write_lists(rules_dir, chosen, counts):
    """The enabled rules and the counts they were decided from."""
    (rules_dir / "directed-fork-rules.txt").write_text(
        "".join(f"{rule}\n" for rule in chosen), encoding="utf-8", newline="\n")
    write_decided_from(rules_dir / DIRECTED_COUNTS, counts)


def _write_probabilities(args, chosen):
    """With ``--probabilities-output``, each listed rule's records per registered polarity."""
    output = getattr(args, "probabilities_output", None)
    if output is None:
        return
    document = probabilities_document(
        chosen, getattr(args, "count_per_polarity", DEFAULT_STEER_FLOOR))
    output.write_text(json.dumps(document, indent=1) + "\n",
                      encoding="utf-8", newline="\n")


def _print_rule(rule, row):
    fires, does_not_fire = row.natural if row.natural is not None else ("?", "?")
    print(f"{rule:12s} fires {fires:>9} does_not_fire {does_not_fire:>9}  "
          f"{row.why_listed or 'always'}")
    for scenario_id, label, polarity, operation in row.variants:
        mark = "*" if polarity in row.lacking else " "
        print(f"    {mark} {scenario_id} {label} ({polarity}): {operation}")


def _print_summary(chosen, cards):
    rare = sum(FIRES in row.lacking for row in chosen.values())
    fires_only = sum(DOES_NOT_FIRE in row.lacking for row in chosen.values())
    for rule, reason in ALWAYS_DIRECTED.items():
        print(f"always listed {rule}: {reason}")
    for rule, reason in NOT_DIRECTED.items():
        print(f"left out {rule}: {reason}")
    print(f"{len(chosen)} rules ({rare} rare, {fires_only} fires-only, "
          f"{sum(not row.by_counts for row in chosen.values())} always), {len(cards)} wording "
          f"cards; * marks a scenario variant of a polarity the counts lack")


#: The script a ``directed-rules`` run is recorded as.
_SCRIPT = Path(__file__).resolve().parents[1] / "rules_catalogue.py"


def cmd_directed_rules(args):
    """Decide the list; with ``--probabilities-output``, record the run in that
    file's directory (``run.json``), the ``inputs`` run ``match-outcomes`` reads.
    Without it the command writes only the committed ``rules/`` files, which have
    no run directory."""
    output = getattr(args, "probabilities_output", None)
    if output is None:
        return _directed_rules(args)
    return run_script(output.parent, lambda: _directed_rules(args), ScriptRun(
        script=_SCRIPT,
        inputs=[args.counts, args.cards_folder, args.forge_editions_path,
                args.forge_cards_path, args.rules_dir]))


def _directed_rules(args):
    rules_dir = args.rules_dir
    counts = json.loads(args.counts.read_text(encoding="utf-8"))
    by_rule = load_scenarios_by_rule(rules_dir)
    chosen = directed_rules(counts, by_rule, registered_polarities(rules_dir))
    from effects.infrastructure.card_editions import read_excluded_cards

    cards, unknown = wording_cards(chosen, by_rule, converted_card_of_face(args.cards_folder),
                                   read_excluded_cards(args.forge_editions_path,
                                                       args.forge_cards_path))
    _write_lists(rules_dir, chosen, counts)
    _write_probabilities(args, chosen)
    (rules_dir / "coverage-wording-cards.txt").write_text(
        "".join(f"{card}\n" for card in cards), encoding="utf-8", newline="\n")
    for rule, row in chosen.items():
        _print_rule(rule, row)
    _print_summary(chosen, cards)
    if unknown:
        print(f"no converted card under {args.cards_folder}: {', '.join(unknown)}")
