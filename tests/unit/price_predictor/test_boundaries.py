"""What the packages see of ``price_predictor``: its entries by layer, each with
its interface, and which way the layers import."""

from __future__ import annotations

import pytest

from tests.unit.boundary_checks import BoundedFolder, import_violations, report

_DOMAIN = BoundedFolder("price_predictor.domain", {
    "card_name_resolver": {"CardNameResolver"},
    "price_model": {
        "EvaluationMetrics", "PriceEstimate", "REPORTING_BUCKETS", "SAMPLING_BUCKETS",
        "TrainedModel", "TransformerConfig",
    },
}, may_reach_inside={
    "price_model": frozenset({"tests/unit/price_predictor/domain/test_price_buckets.py"}),
})
_APPLICATION = BoundedFolder("price_predictor.application", {
    "feature_engineering": {"FeatureEngineering"},
    "price_metrics": {"compute_regression_metrics"},
    "price_transformer": {
        "PriceTransformerPredictor", "TransformerArchitecture", "TransformerTrainingInputs",
        "TransformerTrainingSettings", "evaluate_transformer", "train_transformer",
    },
    "priced_cards": {
        "CardDataPaths", "TrainingSample", "load_parsed_cards", "load_training_samples",
    },
    "sklearn_model": {"SklearnPriceModel", "evaluate_sklearn_model", "train_sklearn_model"},
}, whole_modules=frozenset({"priced_cards", "sklearn_model"}))
_INFRASTRUCTURE = BoundedFolder("price_predictor.infrastructure", {
    "command_line": {"RUN_MANIFESTS", "build_parser", "main"},
    "mtgjson_loader": {"build_printing_data_map"},
    "prediction_service": {"create_app"},
    "price_transformer": {
        "CardPriceTransformerModel", "TransformerTrainingDataset", "encode_printing_data",
        "load_model", "load_versioned_model", "save_model",
    },
    "sklearn_model_files": {
        "ModelNotFoundError", "generate_model_version", "load_model", "save_model",
    },
}, may_reach_inside={
    "mtgjson_loader": frozenset({
        "tests/unit/price_predictor/infrastructure/test_mtgjson_loader.py",
    }),
})

_LAYERS = (_DOMAIN, _APPLICATION, _INFRASTRUCTURE)
_ENTRIES = [(layer, entry) for layer in _LAYERS for entry in sorted(layer.interfaces)]


def _name(value: BoundedFolder | str) -> str:
    return value.prefix if isinstance(value, BoundedFolder) else value


@pytest.mark.parametrize("layer", _LAYERS, ids=_name)
def test_a_layer_holds_only_the_declared_entries(layer):
    assert layer.entries() == set(layer.interfaces)
    assert layer.reexports_nothing(), "importing one entry must not load the others"


@pytest.mark.parametrize(("layer", "entry"), _ENTRIES, ids=_name)
def test_each_entry_declares_the_interface_listed_here(layer, entry):
    assert layer.declared_interface(entry) == layer.interfaces[entry]


@pytest.mark.parametrize("layer", _LAYERS, ids=_name)
def test_code_outside_an_entry_uses_only_its_interface(layer):
    violations = layer.interface_violations()
    assert not violations, report("reaching past an entry's interface:", violations)


def test_the_domain_imports_no_other_layer():
    violations = import_violations(
        _DOMAIN.all_files(),
        lambda module: module.startswith((_APPLICATION.prefix, _INFRASTRUCTURE.prefix)),
    )
    assert not violations, report("price_predictor.domain may not import:", violations)
