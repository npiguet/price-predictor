"""The stage-four CLI surface.

``--surface script`` writes a vocabulary of its own, and every stage-four flag
defaults to absent on the commands stage one already ships — a stage-one
checkpoint must keep working unchanged after a stage-four rebuild exists.
"""

from __future__ import annotations

from pathlib import Path

from tests.unit.effects.cli_args import parse_cli


def parse(*argv: str):
    return parse_cli(argv)


class TestCollectAlteredCards:
    def test_the_defaults_are_the_contracts(self):
        from effects.application.collect_altered_cards import CollectAlteredCardsConfig
        from effects.infrastructure.cli import collector_config

        args = parse(
            "collect-altered-cards", "--effect-records", "records/run",
            "--altered-card-scripts", "inputs/altered-cards",
        )
        records = collector_config(CollectAlteredCardsConfig, args).effect_records
        assert records == Path("records/run")
        assert args.forge_cards_path == Path("../forge/forge-gui/res/cardsfolder/")
        assert args.altered_card_scripts == Path("inputs/altered-cards")
        assert args.altered_card_games == 2
        assert args.decks_per_round == 500

class TestAlteredCardScriptsFlag:
    #: ``train-effect-model`` refuses to parse without a corpus (FR-125
    #: withdrawn), so every trainer parse here carries one.
    _TRAIN = ("train-effect-model", "--corpus", "output/effects/corpus")

    def test_absent_by_default_everywhere_it_appears(self):
        """A stage-one checkpoint keeps working unchanged."""
        for argv in (
            self._TRAIN, ("encode-abilities",), ("evaluate-effect-model",),
        ):
            assert parse(*argv).altered_card_scripts is None, argv
