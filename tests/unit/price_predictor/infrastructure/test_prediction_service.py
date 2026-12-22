"""Tests for the FastAPI prediction server endpoint."""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from price_predictor.application.sklearn_model import SklearnPriceModel
from price_predictor.domain.price_model import PriceEstimate

_BOLT_TEXT = (
    "name: lightning bolt\nmana cost: {R}\ntypes: instant\n"
    "spell[1]: CARDNAME deals 3 damage to any target."
)


def _sklearn_model(
    predicted_price_eur: float = 2.35, version: str = "20260301-143000",
) -> SklearnPriceModel:
    """A sklearn model that predicts a fixed price."""
    import numpy as np

    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([np.log(predicted_price_eur)])

    mock_fe = MagicMock()
    mock_fe.transform.return_value = [[1, 2, 3]]

    return SklearnPriceModel(mock_model, mock_fe, version)


@pytest.fixture
def client() -> TestClient:
    from price_predictor.infrastructure.prediction_service import create_app

    app = create_app(_sklearn_model())
    return TestClient(app)


def _post_card(client: TestClient, text: str) -> Response:
    """POST a converted card to the predict endpoint as plain text."""
    return client.post(
        "/api/v1/predict",
        content=text,
        headers={"Content-Type": "text/plain"},
    )


def _logged_request(client: TestClient, caplog: pytest.LogCaptureFixture, text: str) -> dict:
    """POST a converted card and return the one structured request log entry it wrote."""
    with caplog.at_level(logging.INFO, logger="price_predictor.infrastructure.prediction_service"):
        _post_card(client, text)
    log_entries = [r for r in caplog.records if "evaluate_request" in r.getMessage()]
    assert len(log_entries) == 1
    return json.loads(log_entries[0].getMessage())


class TestPredictEndpoint:
    def test_valid_complete_converted_card_returns_200(self, client: TestClient) -> None:
        response = _post_card(client, _BOLT_TEXT)
        assert response.status_code == 200
        data = response.json()
        assert "sklearn" in data
        assert isinstance(data["sklearn"]["predicted_price_eur"], float)
        assert isinstance(data["sklearn"]["model_version"], str)

    def test_partial_card_only_types_returns_200(self, client: TestClient) -> None:
        response = _post_card(client, "name: test card\ntypes: instant\n")
        assert response.status_code == 200
        assert {"predicted_price_eur", "model_version"} <= response.json()["sklearn"].keys()

    @pytest.mark.parametrize("text,error_mentions", [
        pytest.param("", "", id="empty_body"),
        pytest.param("name: bad card\nmana cost: {R}\n", "types", id="unparseable_body_no_types"),
    ])
    def test_unusable_body_returns_400_with_an_error(
        self, client: TestClient, text: str, error_mentions: str,
    ) -> None:
        response = _post_card(client, text)
        assert response.status_code == 400
        assert error_mentions in response.json()["error"].lower()

    def test_made_up_card_returns_200(self, client: TestClient) -> None:
        response = _post_card(
            client,
            "name: imaginary dragon\nmana cost: {4}{R}{R}\n"
            "types: creature dragon\npower toughness: 6/6\nspell[1]: flying\nspell[2]: haste",
        )
        assert response.status_code == 200
        data = response.json()
        assert data["sklearn"]["predicted_price_eur"] > 0

    def test_response_content_type_is_json(self, client: TestClient) -> None:
        response = _post_card(client, "name: test\ntypes: instant\n")
        assert "application/json" in response.headers["content-type"]


class TestStructuredRequestLogging:
    """Tests for FR-012: structured JSON request logging."""

    def test_success_log_contains_required_fields(
        self, client: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        entry = _logged_request(client, caplog, _BOLT_TEXT)
        assert entry["event"] == "evaluate_request"
        assert "timestamp" in entry
        assert entry["status_code"] == 200
        assert isinstance(entry["latency_ms"], (int, float))
        assert entry["latency_ms"] > 0
        assert entry["card_name"] == "lightning bolt"
        assert entry["card_types"] == ["Instant"]
        assert entry["card_mana_cost"] == "{R}"
        assert isinstance(entry["sklearn_predicted_price_eur"], float)
        assert entry["sklearn_model_version"] == "20260301-143000"

    def test_parse_error_log_contains_required_fields(
        self, client: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        entry = _logged_request(client, caplog, "")
        assert entry["event"] == "evaluate_request"
        assert "timestamp" in entry
        assert entry["status_code"] == 400
        assert isinstance(entry["latency_ms"], (int, float))
        assert entry["latency_ms"] >= 0
        assert "error" in entry

    def test_prediction_error_log_contains_required_fields(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from price_predictor.infrastructure.prediction_service import create_app

        model = _sklearn_model(version="broken-model")
        model.regressor.predict.side_effect = RuntimeError("model crashed")
        error_client = TestClient(create_app(model))

        entry = _logged_request(error_client, caplog, "name: test card\ntypes: instant\n")
        assert entry["event"] == "evaluate_request"
        assert entry["status_code"] == 500
        assert isinstance(entry["latency_ms"], (int, float))
        assert "error" in entry

    def test_log_timestamp_is_iso_format(
        self, client: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        from datetime import datetime

        entry = _logged_request(client, caplog, "name: test\ntypes: instant\n")
        # Should parse as ISO 8601 without error
        datetime.fromisoformat(entry["timestamp"])

    def test_partial_card_log_has_null_mana_cost(
        self, client: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        entry = _logged_request(client, caplog, "name: island\ntypes: basic land island\n")
        assert entry["card_mana_cost"] is None
        assert entry["status_code"] == 200


class TestDualModelResponse:
    """Tests for US2: dual-model response format."""

    def test_both_models_present(self):
        """When both models loaded, response has sklearn and transformer objects."""
        from price_predictor.infrastructure.prediction_service import create_app

        transformer = MagicMock()
        transformer.estimate.return_value = PriceEstimate(0.34, "20260302-090000")
        app = create_app(_sklearn_model(), transformer=transformer)

        response = _post_card(TestClient(app), _BOLT_TEXT)
        assert response.status_code == 200
        data = response.json()
        assert "sklearn" in data
        assert "transformer" in data
        assert isinstance(data["sklearn"]["predicted_price_eur"], float)
        assert isinstance(data["transformer"]["predicted_price_eur"], float)
        assert data["sklearn"]["model_version"] == "20260301-143000"
        assert data["transformer"]["model_version"] == "20260302-090000"

    def test_transformer_null_when_unavailable(self):
        """When no transformer loaded, transformer is null."""
        from price_predictor.infrastructure.prediction_service import create_app

        app = create_app(_sklearn_model())

        response = _post_card(TestClient(app), _BOLT_TEXT)
        assert response.status_code == 200
        data = response.json()
        assert "sklearn" in data
        assert data["transformer"] is None
        assert isinstance(data["sklearn"]["predicted_price_eur"], float)

    def test_a_transformer_that_fails_is_logged_and_left_out(self, caplog):
        from price_predictor.infrastructure.prediction_service import create_app

        transformer = MagicMock()
        transformer.estimate.side_effect = RuntimeError("Tokenizer not loaded")
        app = create_app(_sklearn_model(), transformer=transformer)

        response = _post_card(TestClient(app), _BOLT_TEXT)
        assert response.status_code == 200
        assert response.json()["transformer"] is None
        assert "Transformer prediction failed: Tokenizer not loaded" in caplog.text

    def test_response_schema_structure(self):
        """Response must have exactly sklearn and transformer keys at top level."""
        from price_predictor.infrastructure.prediction_service import create_app

        app = create_app(_sklearn_model(predicted_price_eur=1.0, version="test"))

        data = _post_card(TestClient(app), "name: test\ntypes: instant\n").json()
        assert set(data.keys()) == {"sklearn", "transformer"}
