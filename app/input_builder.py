"""Shared utilities for constructing model input DataFrames and resolving project paths."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_MODEL_PATH = DEFAULT_ARTIFACTS_DIR / "house_price_pipeline.joblib"
DEFAULT_METADATA_PATH = DEFAULT_ARTIFACTS_DIR / "feature_metadata.json"
DEFAULT_COMPARISON_PATH = DEFAULT_ARTIFACTS_DIR / "model_comparison.json"
DEFAULT_IMPORTANCES_PATH = DEFAULT_ARTIFACTS_DIR / "feature_importances.json"

# Column names that are invalid Python identifiers and require Pydantic aliases.
ALIAS_TO_PYTHON: dict[str, str] = {
    "1stFlrSF": "first_flr_sf",
    "2ndFlrSF": "second_flr_sf",
    "3SsnPorch": "three_ssn_porch",
}
PYTHON_TO_ALIAS: dict[str, str] = {v: k for k, v in ALIAS_TO_PYTHON.items()}


def get_artifacts_dir() -> Path:
    """Return the configured artifacts directory."""
    env_dir = os.getenv("ARTIFACTS_DIR")
    return Path(env_dir) if env_dir else DEFAULT_ARTIFACTS_DIR


def get_model_path() -> Path:
    """Return the configured serialized pipeline path."""
    env_path = os.getenv("MODEL_PATH")
    return Path(env_path) if env_path else get_artifacts_dir() / "house_price_pipeline.joblib"


def resolve_data_path(filename: str = "train.csv") -> Path:
    """Resolve a dataset file in `data/` or `DATA/` (case-safe across OSes)."""
    for folder in ("data", "DATA"):
        candidate = PROJECT_ROOT / folder / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Dataset file '{filename}' not found under 'data/' or 'DATA/' in {PROJECT_ROOT}."
    )


def load_feature_metadata(metadata_path: Path | str | None = None) -> dict[str, Any]:
    """Load `feature_metadata.json` from disk."""
    path = Path(metadata_path) if metadata_path else get_artifacts_dir() / "feature_metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Feature metadata not found at {path}. Run `python train.py` first.")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def normalize_record_keys(record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize Pydantic field names / aliases to raw dataset column names."""
    normalized: dict[str, Any] = {}
    for key, value in record.items():
        canonical = PYTHON_TO_ALIAS.get(key, key)
        if canonical in ("Id", "SalePrice"):
            continue
        normalized[canonical] = value
    return normalized


def build_input_dataframe(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    expected_columns: Sequence[str] | None = None,
    defaults: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Build an aligned DataFrame from one or more house feature mappings.

    Ensures identical column order, alias normalization, and default/NaN handling
    between the FastAPI endpoint and the Streamlit local fallback.
    """
    records = [payload] if isinstance(payload, Mapping) else list(payload)
    normalized_rows = [normalize_record_keys(row) for row in records]

    if expected_columns is None:
        return pd.DataFrame(normalized_rows)

    aligned_rows: list[dict[str, Any]] = []
    for row in normalized_rows:
        aligned: dict[str, Any] = {}
        for col in expected_columns:
            val = row.get(col, None)
            if val is None:
                if defaults is not None and col in defaults:
                    val = defaults[col]
                else:
                    val = np.nan
            aligned[col] = val
        aligned_rows.append(aligned)

    return pd.DataFrame(aligned_rows, columns=list(expected_columns))
