"""Tests for evaluate_sklearn_model."""

from __future__ import annotations

from pathlib import Path

import pytest

from price_predictor.application.priced_cards import CardDataPaths
from price_predictor.application.sklearn_model import (
    SklearnPriceModel,
    evaluate_sklearn_model,
    train_sklearn_model,
)
from price_predictor.infrastructure.sklearn_model_files import ModelNotFoundError


@pytest.fixture
def trained_model_path(fixtures_dir: Path, tmp_path: Path) -> Path:
    result = train_sklearn_model(
        cards=CardDataPaths(
            output_dir=fixtures_dir / "converted_cards",
            prices_path=fixtures_dir / "allprices_sample.json",
            printings_path=fixtures_dir / "allprintings_sample.json",
        ),
        output_path=tmp_path,
        validation_fraction=0.2,
        random_seed=42,
    )
    return result.model_path


@pytest.fixture
def evaluate_kwargs(fixtures_dir: Path, trained_model_path: Path) -> dict:
    return {
        "model_path": trained_model_path,
        "cards": CardDataPaths(
            output_dir=fixtures_dir / "converted_cards",
            prices_path=fixtures_dir / "allprices_sample.json",
            printings_path=fixtures_dir / "allprintings_sample.json",
        ),
        "validation_fraction": 0.2,
        "random_seed": 42,
    }


class TestEvaluateSklearnModel:
    def test_evaluate_returns_metrics(self, evaluate_kwargs: dict) -> None:
        result = evaluate_sklearn_model(**evaluate_kwargs)
        assert result.metrics.sample_count > 0
        assert result.metrics.mean_absolute_error_eur >= 0
        assert result.metrics.median_percentage_error >= 0
        assert 0 <= result.metrics.top_20_overlap <= 1.0

    def test_per_card_breakdown(self, evaluate_kwargs: dict) -> None:
        result = evaluate_sklearn_model(**evaluate_kwargs)
        assert result.per_card is not None
        assert len(result.per_card) == result.metrics.sample_count
        for entry in result.per_card:
            assert "name" in entry
            assert "actual_price_eur" in entry
            assert "predicted_price_eur" in entry

    def test_reproducible_evaluation(self, evaluate_kwargs: dict) -> None:
        r1 = evaluate_sklearn_model(**evaluate_kwargs)
        r2 = evaluate_sklearn_model(**evaluate_kwargs)
        assert r1.metrics.mean_absolute_error_eur == r2.metrics.mean_absolute_error_eur
        assert r1.metrics.median_percentage_error == r2.metrics.median_percentage_error

    def test_model_not_found_raises(self, fixtures_dir: Path) -> None:
        with pytest.raises(ModelNotFoundError):
            evaluate_sklearn_model(
                model_path=Path("nonexistent.joblib"),
                cards=CardDataPaths(
                    output_dir=fixtures_dir / "converted_cards",
                    prices_path=fixtures_dir / "allprices_sample.json",
                    printings_path=fixtures_dir / "allprintings_sample.json",
                ),
            )


def test_predictions_and_metrics_name_the_training_run_of_the_latest_copy(
    trained_model_path: Path, evaluate_kwargs: dict,
) -> None:
    latest = trained_model_path.with_name("latest.joblib")

    assert SklearnPriceModel.load(latest).version == trained_model_path.stem
    assert evaluate_sklearn_model(
        **{**evaluate_kwargs, "model_path": latest},
    ).model_version == trained_model_path.stem
