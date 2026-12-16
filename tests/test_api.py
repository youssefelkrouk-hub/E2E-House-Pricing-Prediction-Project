"""Integration tests for the FastAPI House Price Prediction service."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint(api_client: TestClient) -> None:
    """GET /health returns 200 and reports loaded model."""
    response = api_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"]
    assert body["model_version"]


def test_predict_full_payload(
    api_client: TestClient, full_house_payload: dict[str, Any]
) -> None:
    """POST /predict with a complete valid payload returns a plausible USD price."""
    response = api_client.post("/predict", json=full_house_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["currency"] == "USD"
    assert 20_000.0 <= body["predicted_price"] <= 1_000_000.0
    assert body["model_name"]
    assert body["model_version"]


def test_predict_minimal_payload(
    api_client: TestClient, minimal_house_payload: dict[str, Any]
) -> None:
    """POST /predict with only critical required fields returns 200."""
    response = api_client.post("/predict", json=minimal_house_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_price"] > 0.0
    assert body["currency"] == "USD"


def test_predict_python_field_names(
    api_client: TestClient, minimal_house_payload: dict[str, Any]
) -> None:
    """POST /predict accepts Python-safe field names (`first_flr_sf`, `second_flr_sf`)."""
    payload = dict(minimal_house_payload)
    payload["first_flr_sf"] = payload.pop("1stFlrSF")
    payload["second_flr_sf"] = payload.pop("2ndFlrSF")

    response = api_client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["predicted_price"] > 0.0


def test_predict_missing_required_field_returns_422(
    api_client: TestClient, minimal_house_payload: dict[str, Any]
) -> None:
    """Omitting a required field must fail Pydantic validation with 422."""
    payload = dict(minimal_house_payload)
    payload.pop("OverallQual")

    response = api_client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_invalid_type_returns_422(
    api_client: TestClient, minimal_house_payload: dict[str, Any]
) -> None:
    """Passing a non-numeric value for a numeric field must return 422."""
    payload = dict(minimal_house_payload)
    payload["GrLivArea"] = "huge_house"

    response = api_client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_overall_qual_out_of_bounds_returns_422(
    api_client: TestClient, minimal_house_payload: dict[str, Any]
) -> None:
    """`OverallQual` outside [1, 10] must return 422."""
    for bad_qual in (0, 11):
        payload = dict(minimal_house_payload)
        payload["OverallQual"] = bad_qual
        response = api_client.post("/predict", json=payload)
        assert response.status_code == 422


def test_predict_returns_503_when_model_missing(
    monkeypatch, tmp_path, minimal_house_payload: dict[str, Any]
) -> None:
    """Missing model artifact puts /health in degraded mode and returns 503 on /predict."""
    missing_path = tmp_path / "does_not_exist.joblib"
    monkeypatch.setenv("MODEL_PATH", str(missing_path))

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
        assert health.json()["status"] == "degraded"

        pred = client.post("/predict", json=minimal_house_payload)
        assert pred.status_code == 503
