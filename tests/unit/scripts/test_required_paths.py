"""Draft, sealed and effects commands that once defaulted a path under ``output/`` or
``models/`` take it as a required flag: started without it they
exit with a usage error naming it, and ``--help`` names no such default."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.unit.scripts.command_driver import Ended, run_all

REPO = Path(__file__).resolve().parents[3]

_DRAFT_CARDS = ("--cards-path",)
_GRID = ("checkpoint.pt",)
# The embedding probes refuse in turn: their inputs, then their output, then a
# script's own flags.
_BATTERY_INPUTS = ("--checkpoint", "--abilities-root")
_INPUTS_GIVEN = ("--checkpoint", "c.pt", "--abilities-root", "abilities")

# (command line after the interpreter, the flags its usage error must name)
COMMANDS = {
    "draft analyze-generated-decks": (["-m", "draft", "analyze-generated-decks"], _DRAFT_CARDS),
    "draft train-draft-agent-online": (["-m", "draft", "train-draft-agent-online"], _DRAFT_CARDS),
    "draft validate-builder": (["-m", "draft", "validate-builder"], _DRAFT_CARDS),
    "draft generate-draft-data": (["-m", "draft", "generate-draft-data"], _DRAFT_CARDS),
    "draft train-draft-agent": (["-m", "draft", "train-draft-agent"], _DRAFT_CARDS),
    "draft train-draft-agent-rl": (
        ["-m", "draft", "train-draft-agent-rl", "--checkpoint", "reference.pt"], _DRAFT_CARDS),
    "analyze_draft_lanes": (["scripts/analyze_draft_lanes.py"], _DRAFT_CARDS),
    "analyze_lane_discipline": (["scripts/analyze_lane_discipline.py"], _DRAFT_CARDS),
    "analyze_pick_quality": (["scripts/analyze_pick_quality.py"], _DRAFT_CARDS),
    "pick_metric_alignment": (["scripts/pick_metric_alignment.py"], _DRAFT_CARDS),
    "analyze_prefix_deck_value": (
        ["scripts/analyze_prefix_deck_value.py"], ("--cards-path", "--scorer", "--picker")),
    "analyze_winrates": (["scripts/analyze_winrates.py"], _DRAFT_CARDS),
    "compare_deck_builders": (
        ["scripts/compare_deck_builders.py"], ("--cards-path", "--output-dir")),
    "embedding_effective_rank": (
        ["scripts/embedding_effective_rank.py"],
        ("--encoder-checkpoint", "--vocab-path", "--cards-folder")),
    "split_half_reliability": (
        ["scripts/split_half_reliability.py"], ("--cards-played", "--cards-folder")),
    "effect_sweep_arm": (
        ["scripts/effect_sweep_arm.py"],
        ("--vocab-path", "--altered-card-scripts", "--probe-set-dir")),
    "plot_effect_model_training": (
        ["scripts/plot_effect_model_training.py"], ("--runs-dir", "--out-dir")),
    "rule_entity_audit": (["scripts/rule_entity_audit.py"], ("--corpus", "--output")),
    "analyze_keyword_combat_avoidance": (
        ["scripts/analyze_keyword_combat_avoidance.py", "records"],
        ("--cards-folder", "--tokenscripts", "--altered-card-scripts")),
    "effect_embedding_probes/build_texts": (
        ["scripts/effect_embedding_probes/build_texts.py"], _BATTERY_INPUTS),
    "effect_embedding_probes/build_texts, its inputs given": (
        ["scripts/effect_embedding_probes/build_texts.py", *_INPUTS_GIVEN], ("--reports-dir",)),
    "effect_embedding_probes/build_texts, its reports too": (
        ["scripts/effect_embedding_probes/build_texts.py", *_INPUTS_GIVEN, "--reports-dir", "r"],
        ("--altered-card-scripts",)),
    "effect_embedding_probes/effect_profiles": (
        ["scripts/effect_embedding_probes/effect_profiles.py"], _BATTERY_INPUTS),
    "effect_embedding_probes/effect_profiles, its inputs given": (
        ["scripts/effect_embedding_probes/effect_profiles.py", *_INPUTS_GIVEN],
        ("--reports-dir",)),
    "effect_knowledge_probes/run": (
        ["scripts/effect_knowledge_probes/run.py"], ("--reports-dir",)),
    "effect_knowledge_probes/combat_grid": (
        ["scripts/effect_knowledge_probes/combat_grid.py", *_GRID], ("--probe-set-dir",)),
    "effect_knowledge_probes/damage_grid": (
        ["scripts/effect_knowledge_probes/damage_grid.py", *_GRID], ("--probe-set-dir",)),
    "effect_knowledge_probes/evasion_grid": (
        ["scripts/effect_knowledge_probes/evasion_grid.py", *_GRID], ("--probe-set-dir",)),
    "effect_knowledge_probes/ladder_check": (
        ["scripts/effect_knowledge_probes/ladder_check.py", *_GRID], ("--probe-set-dir",)),
}

# Under ``output/`` or ``models/``, over line wraps
_PRE_LAYOUT_PATH = re.compile(r"\b(?:output|models)/")


@pytest.fixture(scope="module")
def ended() -> dict[tuple[str, str], Ended]:
    """How each command ended, by its name and what was added to it: nothing,
    or ``--help``."""
    keys = [(name, added) for name in COMMANDS for added in ("", "--help")]
    command_lines = [[*COMMANDS[name][0], *added.split()] for name, added in keys]
    return dict(zip(keys, run_all(command_lines, REPO)))


def _entry(help_text: str, flag: str) -> str:
    """The help text of one flag: its line to the next flag's."""
    found = re.search(rf"^ {{2}}{re.escape(flag)}\b.*?(?=^ {{2}}-|\Z)", help_text,
                      re.MULTILINE | re.DOTALL)
    assert found, f"{flag} is not in --help: {help_text}"
    return found.group(0)


@pytest.mark.parametrize("name", COMMANDS)
def test_started_without_its_path_flags_the_command_refuses_naming_them(name, ended):
    _command, flags = COMMANDS[name]
    result = ended[name, ""]
    assert result.code == 2, result.stderr[-600:]
    # After the usage, which names every flag, the optional ones included.
    _usage, _, error = result.stderr.rpartition(" error: ")
    for flag in flags:
        assert flag in error, f"{flag} not named in: {result.stderr[-600:]}"


@pytest.mark.parametrize("name", COMMANDS)
def test_help_names_no_default_under_output_or_models_for_those_flags(name, ended):
    _command, flags = COMMANDS[name]
    result = ended[name, "--help"]
    assert result.code == 0, result.stderr[-600:]
    for flag in flags:
        entry = _entry(result.stdout, flag)
        assert not _PRE_LAYOUT_PATH.search(entry), entry
