"""``train-effect-model --relation-values on|off`` (story 4 acceptance 5)."""

from __future__ import annotations

import pytest

from effects.application.train_effect_model import TrainEffectModelConfig, on_off
from tests.unit.effects.cli_args import parse_cli


def parse(*argv: str):
    return parse_cli(["train-effect-model", "--corpus", "c", *argv])


def test_the_default_is_on():
    assert parse().relation_values is True
    assert TrainEffectModelConfig.__dataclass_fields__["relation_values"].default is True


def test_off_is_accepted_and_anything_else_refused():
    assert parse("--relation-values", "on").relation_values is True
    assert parse("--relation-values", "off").relation_values is False
    with pytest.raises(SystemExit):
        parse("--relation-values", "maybe")
    with pytest.raises(ValueError):
        on_off("true")


def test_a_resume_refuses_a_change_of_relation_values():
    """A config field is compared on resume unless it declares otherwise."""
    from effects.application.run_settings import free_on_resume
    from effects.application.train_effect_model import TrainEffectModelConfig

    assert "relation_values" not in free_on_resume(TrainEffectModelConfig)


def test_off_builds_a_model_without_value_parameters():
    from effects.domain.effect_predictor import EffectPredictor, EffectPredictorConfig

    config = EffectPredictorConfig(global_features=2, act_features=2, player_features=2,
                               card_features=2, ability_features=2, d_model=8, n_heads=2,
                               n_layers=1, ff_dim=16,
                               relation_values=False)
    names = dict(EffectPredictor(config).named_parameters())
    assert "trunk.layers.0.rel_k" in names and "trunk.layers.0.rel_v" not in names


def test_the_selection_set_is_looked_for_under_the_reports_dir():
    """contracts/cli.md: ``--reports-dir`` names where the selection set is found."""
    from pathlib import Path

    assert Path(parse("--reports-dir", "elsewhere").reports_dir) == Path("elsewhere")
