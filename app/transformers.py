"""Custom Scikit-Learn transformers for the Ames Housing pipeline."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Categorical columns in Ames Housing where NaN semantically means "feature absent".
NONE_MEANS_ABSENT: tuple[str, ...] = (
    "Alley",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
    "Fence",
    "MiscFeature",
    "MasVnrType",
)

ENGINEERED_FEATURES: tuple[str, ...] = (
    "HouseAge",
    "RemodelAge",
    "TotalSF",
    "TotalBathrooms",
    "TotalPorchSF",
    "HasPool",
    "HasGarage",
    "HasFireplace",
)


def _to_dataframe(
    X: pd.DataFrame | Sequence[Sequence[object]] | np.ndarray,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Convert supported tabular inputs into a copied pandas DataFrame."""
    if isinstance(X, pd.DataFrame):
        return X.copy()
    return pd.DataFrame(X, columns=list(columns) if columns is not None else None)


def _numeric_series(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    """Return a float Series for `col`, falling back to `default` when absent or NaN."""
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").fillna(default).astype(float)


class AmesImputer(BaseEstimator, TransformerMixin):
    """Impute Ames Housing missing values without train/test leakage.

    Matches notebook 02 / utils.py logic:
    - Columns in `NONE_MEANS_ABSENT` are filled with `"None"`.
    - Remaining numeric columns are filled with the training median.
    - Remaining categorical columns are filled with the training mode.
    """

    def __init__(self, none_means_absent: Iterable[str] = NONE_MEANS_ABSENT) -> None:
        self.none_means_absent = tuple(none_means_absent)

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "AmesImputer":
        """Learn column schemas, training medians, and training modes."""
        df = _to_dataframe(X)
        for drop_col in ("Id", "SalePrice"):
            if drop_col in df.columns:
                df = df.drop(columns=[drop_col])

        self.expected_columns_: list[str] = list(df.columns)
        self.feature_names_in_ = np.asarray(self.expected_columns_, dtype=object)
        self.n_features_in_ = len(self.expected_columns_)

        none_set = set(self.none_means_absent)
        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.fill_values_: dict[str, float | str] = {}

        for col in self.expected_columns_:
            if col in none_set:
                self.categorical_cols_.append(col)
                self.fill_values_[col] = "None"
            elif pd.api.types.is_numeric_dtype(df[col]):
                self.numeric_cols_.append(col)
                median_val = df[col].median()
                self.fill_values_[col] = 0.0 if pd.isna(median_val) else float(median_val)
            else:
                self.categorical_cols_.append(col)
                modes = df[col].dropna().mode()
                self.fill_values_[col] = str(modes.iloc[0]) if not modes.empty else "None"

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply learned imputations and enforce expected raw feature columns."""
        df = _to_dataframe(X, columns=getattr(self, "expected_columns_", None))

        # Add any missing optional columns as NaN so they receive learned defaults.
        for col in self.expected_columns_:
            if col not in df.columns:
                df[col] = np.nan

        df = df[self.expected_columns_].copy()

        for col in self.numeric_cols_:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(self.fill_values_[col])

        for col in self.categorical_cols_:
            fill_val = str(self.fill_values_[col])
            series = df[col].where(df[col].notna(), fill_val)
            df[col] = series.astype(str)

        return df

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Return output column names for Scikit-Learn introspection."""
        if hasattr(self, "expected_columns_"):
            return np.asarray(self.expected_columns_, dtype=object)
        if input_features is not None:
            return np.asarray(list(input_features), dtype=object)
        return np.asarray([], dtype=object)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain features matching `create_features` in `utils.py` / notebook 02.

    Produces `HouseAge`, `RemodelAge`, `TotalSF`, `TotalBathrooms`,
    `TotalPorchSF`, `HasPool`, `HasGarage`, and `HasFireplace`, while remaining
    resilient if optional source columns are absent or NaN at inference time.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FeatureEngineer":
        """Store input feature names for Scikit-Learn compatibility."""
        df = _to_dataframe(X)
        self.input_columns_: list[str] = list(df.columns)
        self.feature_names_in_ = np.asarray(self.input_columns_, dtype=object)
        self.n_features_in_ = len(self.input_columns_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute engineered house features on a copy of `X`."""
        df = _to_dataframe(X, columns=getattr(self, "input_columns_", None))

        yr_sold = _numeric_series(df, "YrSold", default=2008.0)
        year_built = _numeric_series(df, "YearBuilt", default=1973.0)
        year_remod = _numeric_series(df, "YearRemodAdd", default=1994.0)

        df["HouseAge"] = yr_sold - year_built
        df["RemodelAge"] = yr_sold - year_remod
        df["TotalSF"] = (
            _numeric_series(df, "TotalBsmtSF")
            + _numeric_series(df, "1stFlrSF")
            + _numeric_series(df, "2ndFlrSF")
        )
        df["TotalBathrooms"] = (
            _numeric_series(df, "FullBath")
            + _numeric_series(df, "BsmtFullBath")
            + 0.5 * (_numeric_series(df, "HalfBath") + _numeric_series(df, "BsmtHalfBath"))
        )
        df["TotalPorchSF"] = (
            _numeric_series(df, "OpenPorchSF")
            + _numeric_series(df, "EnclosedPorch")
            + _numeric_series(df, "3SsnPorch")
            + _numeric_series(df, "ScreenPorch")
        )
        df["HasPool"] = (_numeric_series(df, "PoolArea") > 0).astype(int)
        df["HasGarage"] = (_numeric_series(df, "GarageArea") > 0).astype(int)
        df["HasFireplace"] = (_numeric_series(df, "Fireplaces") > 0).astype(int)

        return df

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Return input columns plus engineered feature names."""
        base = list(
            input_features
            if input_features is not None
            else getattr(self, "input_columns_", [])
        )
        for col in ENGINEERED_FEATURES:
            if col not in base:
                base.append(col)
        return np.asarray(base, dtype=object)
