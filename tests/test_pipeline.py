"""Unit tests for custom transformers, Scikit-Learn pipeline, and training artifacts."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.input_builder import build_input_dataframe
from app.transformers import FeatureEngineer


def test_feature_engineer_exact_formulas() -> None:
    """Verify hand-calculated values for all engineered features including half-baths."""
    raw = pd.DataFrame(
        [
            {
                "YrSold": 2010,
                "YearBuilt": 2000,
                "YearRemodAdd": 2005,
                "TotalBsmtSF": 800,
                "1stFlrSF": 1000,
                "2ndFlrSF": 500,
                "FullBath": 2,
                "BsmtFullBath": 1,
                "HalfBath": 1,
                "BsmtHalfBath": 1,
                "OpenPorchSF": 40,
                "EnclosedPorch": 20,
                "3SsnPorch": 10,
                "ScreenPorch": 30,
                "PoolArea": 0,
                "GarageArea": 480,
                "Fireplaces": 2,
            },
            {
                "YrSold": 2008,
                "YearBuilt": 1950,
                "YearRemodAdd": 1990,
                "TotalBsmtSF": 600,
                "1stFlrSF": 900,
                "2ndFlrSF": 0,
                "FullBath": 1,
                "BsmtFullBath": 0,
                "HalfBath": 1,
                "BsmtHalfBath": 0,
                "OpenPorchSF": 0,
                "EnclosedPorch": 0,
                "3SsnPorch": 0,
                "ScreenPorch": 0,
                "PoolArea": 250,
                "GarageArea": 0,
                "Fireplaces": 0,
            },
        ]
    )

    fe = FeatureEngineer().fit(raw)
    out = fe.transform(raw)

    assert list(out["HouseAge"]) == [10.0, 58.0]
    assert list(out["RemodelAge"]) == [5.0, 18.0]
    assert list(out["TotalSF"]) == [2300.0, 1500.0]
    assert list(out["TotalBathrooms"]) == [4.0, 1.5]
    assert list(out["TotalPorchSF"]) == [100.0, 0.0]
    assert list(out["HasPool"]) == [0, 1]
    assert list(out["HasGarage"]) == [1, 0]
    assert list(out["HasFireplace"]) == [1, 0]


def test_feature_engineer_missing_optional_columns() -> None:
    """FeatureEngineer should not fail when optional columns are omitted."""
    minimal = pd.DataFrame(
        [
            {
                "YrSold": 2009,
                "YearBuilt": 1999,
                "YearRemodAdd": 2001,
                "1stFlrSF": 1200,
                "FullBath": 2,
            }
        ]
    )
    out = FeatureEngineer().fit_transform(minimal)
    assert out.loc[0, "HouseAge"] == pytest.approx(10.0)
    assert out.loc[0, "RemodelAge"] == pytest.approx(8.0)
    assert out.loc[0, "TotalSF"] == pytest.approx(1200.0)
    assert out.loc[0, "TotalBathrooms"] == pytest.approx(2.0)


def test_pipeline_handles_nans_in_secondary_columns(
    trained_pipeline,
    feature_metadata: dict[str, Any],
    minimal_house_payload: dict[str, Any],
) -> None:
    """Pipeline must impute NaNs cleanly and return a finite positive USD price."""
    expected_cols = feature_metadata["raw_columns"]
    df = build_input_dataframe(minimal_house_payload, expected_columns=expected_cols)
    # Explicitly inject NaNs into several secondary numeric & categorical columns.
    df.loc[0, "LotFrontage"] = np.nan
    df.loc[0, "GarageYrBlt"] = np.nan
    df.loc[0, "MasVnrArea"] = np.nan
    df.loc[0, "Alley"] = np.nan
    df.loc[0, "Electrical"] = np.nan
    df.loc[0, "PoolQC"] = np.nan

    pred = float(trained_pipeline.predict(df)[0])
    assert math.isfinite(pred)
    assert 20_000.0 <= pred <= 1_000_000.0


def test_pipeline_handles_unknown_categories(
    trained_pipeline,
    feature_metadata: dict[str, Any],
    full_house_payload: dict[str, Any],
) -> None:
    """Unseen categorical values (e.g. Neighborhood='Atlantis') must not crash inference."""
    payload = dict(full_house_payload)
    payload["Neighborhood"] = "Atlantis"
    payload["Exterior1st"] = "MartianBrick"

    df = build_input_dataframe(
        payload,
        expected_columns=feature_metadata["raw_columns"],
    )
    pred = float(trained_pipeline.predict(df)[0])
    assert math.isfinite(pred)
    assert pred > 0.0


def test_pipeline_is_deterministic_and_plausible(
    trained_pipeline,
    feature_metadata: dict[str, Any],
    full_house_payload: dict[str, Any],
) -> None:
    """Repeated predictions on identical input must match and fall in plausible USD range."""
    df = build_input_dataframe(
        full_house_payload,
        expected_columns=feature_metadata["raw_columns"],
    )
    pred_1 = float(trained_pipeline.predict(df)[0])
    pred_2 = float(trained_pipeline.predict(df)[0])

    assert pred_1 == pytest.approx(pred_2, rel=1e-12)
    assert 20_000.0 <= pred_1 <= 1_000_000.0


def test_model_comparison_artifact_schema(model_comparison: dict[str, Any]) -> None:
    """`model_comparison.json` must contain 8 models with required keys and statuses."""
    assert "metadata" in model_comparison
    models = model_comparison.get("models", [])
    assert len(models) == 8

    required_keys = {"name", "mae", "rmse", "r2", "mape", "status", "notes"}
    for entry in models:
        assert required_keys.issubset(entry.keys())
        assert entry["status"] in {"ok", "unstable"}

    lr_entries = [m for m in models if m["name"] == "Linear Regression"]
    assert len(lr_entries) == 1
    assert lr_entries[0]["status"] == "unstable"
