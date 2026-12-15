

def test_the_relation_tables_norms_are_reported_beside_the_groups():
    """Each table set's pre-clip norm, read with the group norms."""
    import torch

    from effects.application.training_log import format_norms
    from effects.application.training_loop import _table_norms, relation_tables
    from effects.domain.effect_predictor import EffectPredictor, EffectPredictorConfig

    model = EffectPredictor(EffectPredictorConfig(
        global_features=2, act_features=2, player_features=2, card_features=2,
        ability_features=2, d_model=8, n_heads=2, n_layers=2, ff_dim=16))
    tables = relation_tables(model)
    assert {name: len(params) for name, params in tables.items()} == {
        "rel_k_norm": 2, "rel_v_norm": 2}
    for params in tables.values():
        for param in params:
            param.grad = torch.full_like(param, 0.5)
    norms = _table_norms(tables)
    expected = (2 * tables["rel_k_norm"][0].numel()) ** 0.5 * 0.5
    assert abs(norms["rel_k_norm"].item() - expected) < 1e-4
    line = format_norms(
        {"encoder": 1.0, "predictor": 2.0, **{k: v.item() for k, v in norms.items()}})
    assert "rel_k_norm" in line and "rel_v_norm" in line


def test_the_deviance_line_sums_up_each_stratums_items_by_head():
    """contracts/cli.md: per stratum, each head's mean explained deviance over
    the items it scored, and how many; a head with none is not shown."""
    from effects.application.control_score import ControlScore, StratumScore
    from effects.application.run_reporter import format_deviance

    card = StratumScore({}, {"deviance": {"affected": 0.2, "damage_taken": 0.4,
                                          "verdict.can_play": 0.5,
                                          "global.turn_structure_change": 0.1,
                                          "created_objects.present": -0.3,
                                          "created_objects.count": 0.1}})
    game = StratumScore({}, {"deviance": {}})
    line = format_deviance(ControlScore({"card-disjoint": card, "game-disjoint": game}, 0.5))
    assert line == (
        "deviance by head: card-disjoint per_entity 0.300 (2) verdict 0.500 (1) "
        "created_objects -0.100 (2) global 0.100 (1) | game-disjoint none")


def test_the_deviance_items_lines_give_each_item_by_head_with_its_frozen_error():
    """contracts/cli.md: one line per stratum, every item it scored grouped
    by head as ``term value±error``, the value clipped as the head's mean
    reads it; a stratum with none says so."""
    from effects.application.control_score import ControlScore, StratumScore
    from effects.application.run_reporter import format_deviance_items

    card = StratumScore({}, {"deviance": {"verdict.can_play": 0.5, "affected": 0.2,
                                          "created_objects.present": -1.0,
                                          "damage_taken": 0.4123}},
                        deviance_errors={"verdict.can_play": 0.021, "affected": 0.0124,
                                         "created_objects.present": 0.05,
                                         "damage_taken": 0.031, "verdict.unscored": 0.09})
    game = StratumScore({}, {"deviance": {}}, deviance_errors={"affected": 0.01})
    lines = format_deviance_items(ControlScore({"game-disjoint": game, "card-disjoint": card},
                                               0.5))
    assert lines == [
        "deviance items, card-disjoint: per_entity affected 0.200±0.012 damage_taken 0.412±0.031"
        " | verdict can_play 0.500±0.021 | created_objects present -1.000±0.050",
        "deviance items, game-disjoint: none"]


def test_the_control_line_prints_each_stratums_components_then_control_and_best():
    """FR-075, contracts/cli.md: per stratum probes, grids, rule_tests,
    deviance and score, then the control score and the run's best."""
    from effects.application.control_score import ControlScore, StratumScore
    from effects.application.run_reporter import format_control

    def stratum(values):
        return StratumScore(dict(zip(("probes", "grids", "rule_tests", "deviance"), values)), {})

    control = ControlScore({"card-disjoint": stratum((0.4, 0.2, 0.6, 0.0)),
                            "game-disjoint": stratum((0.1, 0.1, 0.1, 0.1))}, 0.5)
    line = format_control(control, 0.33)
    assert line == (
        "card-disjoint probes 0.400 grids 0.200 rule_tests 0.600 deviance 0.000 score 0.300"
        " | game-disjoint probes 0.100 grids 0.100 rule_tests 0.100 deviance 0.100 score 0.100"
        " | control 0.200 | best 0.330")
    assert format_control(control, None).endswith("| best none")
