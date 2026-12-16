"""Train and evaluate Ames Housing regression models and export production artifacts."""

from __future__ import annotations

import json
import logging
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from app.input_builder import ALIAS_TO_PYTHON, get_artifacts_dir, resolve_data_path
from app.transformers import ENGINEERED_FEATURES, NONE_MEANS_ABSENT, AmesImputer, FeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("train")

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Reference metrics from the user context / notebooks for regression-guard reporting.
CONTEXT_REFERENCE_METRICS: dict[str, dict[str, float | None]] = {
    "Gradient Boosting": {"mae": 16122.0, "rmse": 26548.0, "r2": 0.9081, "mape": 0.096},
    "Gradient Boosting (Tuned)": {"mae": 16096.0, "rmse": 27124.0, "r2": 0.9041, "mape": 0.098},
    "Random Forest": {"mae": 17754.0, "rmse": 29631.0, "r2": 0.8855, "mape": 0.107},
    "Ridge": {"mae": 19588.0, "rmse": 35807.0, "r2": 0.8328, "mape": 0.119},
    "Decision Tree": {"mae": 24766.0, "rmse": 38696.0, "r2": 0.8048, "mape": 0.145},
    "KNN (k=5)": {"mae": 24804.0, "rmse": 42990.0, "r2": 0.7591, "mape": 0.154},
    "Lasso": {"mae": 22336.0, "rmse": 65480.0, "r2": 0.4410, "mape": 0.133},
    "Linear Regression": {"mae": None, "rmse": None, "r2": None, "mape": None},
}

REQUIRED_FIELDS: tuple[str, ...] = (
    "OverallQual",
    "GrLivArea",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "GarageCars",
    "YearBuilt",
    "YearRemodAdd",
    "YrSold",
    "Neighborhood",
    "FullBath",
    "HalfBath",
    "LotArea",
)

FEATURE_SECTIONS: dict[str, str] = {
    # Qualité & état
    "OverallQual": "Qualité & état",
    "OverallCond": "Qualité & état",
    "ExterQual": "Qualité & état",
    "ExterCond": "Qualité & état",
    "BsmtQual": "Qualité & état",
    "BsmtCond": "Qualité & état",
    "HeatingQC": "Qualité & état",
    "KitchenQual": "Qualité & état",
    "Functional": "Qualité & état",
    "FireplaceQu": "Qualité & état",
    "GarageQual": "Qualité & état",
    "GarageCond": "Qualité & état",
    "PoolQC": "Qualité & état",
    # Surfaces
    "GrLivArea": "Surfaces",
    "TotalBsmtSF": "Surfaces",
    "1stFlrSF": "Surfaces",
    "2ndFlrSF": "Surfaces",
    "LotArea": "Surfaces",
    "LotFrontage": "Surfaces",
    "MasVnrArea": "Surfaces",
    "BsmtFinSF1": "Surfaces",
    "BsmtFinSF2": "Surfaces",
    "BsmtUnfSF": "Surfaces",
    "LowQualFinSF": "Surfaces",
    "GarageArea": "Surfaces",
    "WoodDeckSF": "Surfaces",
    "OpenPorchSF": "Surfaces",
    "EnclosedPorch": "Surfaces",
    "3SsnPorch": "Surfaces",
    "ScreenPorch": "Surfaces",
    "PoolArea": "Surfaces",
    # Pièces & équipements
    "FullBath": "Pièces & équipements",
    "HalfBath": "Pièces & équipements",
    "BsmtFullBath": "Pièces & équipements",
    "BsmtHalfBath": "Pièces & équipements",
    "BedroomAbvGr": "Pièces & équipements",
    "KitchenAbvGr": "Pièces & équipements",
    "TotRmsAbvGrd": "Pièces & équipements",
    "Fireplaces": "Pièces & équipements",
    "Heating": "Pièces & équipements",
    "CentralAir": "Pièces & équipements",
    "Electrical": "Pièces & équipements",
    "BsmtExposure": "Pièces & équipements",
    "BsmtFinType1": "Pièces & équipements",
    "BsmtFinType2": "Pièces & équipements",
    # Extérieur & garage
    "GarageCars": "Extérieur & garage",
    "GarageType": "Extérieur & garage",
    "GarageYrBlt": "Extérieur & garage",
    "GarageFinish": "Extérieur & garage",
    "PavedDrive": "Extérieur & garage",
    "RoofStyle": "Extérieur & garage",
    "RoofMatl": "Extérieur & garage",
    "Exterior1st": "Extérieur & garage",
    "Exterior2nd": "Extérieur & garage",
    "MasVnrType": "Extérieur & garage",
    "Foundation": "Extérieur & garage",
    "Fence": "Extérieur & garage",
    "MiscFeature": "Extérieur & garage",
    "MiscVal": "Extérieur & garage",
    # Localisation & vente
    "Neighborhood": "Localisation & vente",
    "MSZoning": "Localisation & vente",
    "MSSubClass": "Localisation & vente",
    "Street": "Localisation & vente",
    "Alley": "Localisation & vente",
    "LotShape": "Localisation & vente",
    "LandContour": "Localisation & vente",
    "Utilities": "Localisation & vente",
    "LotConfig": "Localisation & vente",
    "LandSlope": "Localisation & vente",
    "Condition1": "Localisation & vente",
    "Condition2": "Localisation & vente",
    "BldgType": "Localisation & vente",
    "HouseStyle": "Localisation & vente",
    "YearBuilt": "Localisation & vente",
    "YearRemodAdd": "Localisation & vente",
    "MoSold": "Localisation & vente",
    "YrSold": "Localisation & vente",
    "SaleType": "Localisation & vente",
    "SaleCondition": "Localisation & vente",
}

DOMAIN_BOUNDS: dict[str, tuple[float, float]] = {
    "OverallQual": (1, 10),
    "OverallCond": (1, 10),
    "MoSold": (1, 12),
}


def set_global_seeds(seed: int = RANDOM_STATE) -> None:
    """Fix Python and NumPy RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def load_raw_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load `train.csv`, drop `Id`, and split into raw features and `SalePrice`."""
    data_path = resolve_data_path("train.csv")
    logger.info("Loading dataset from %s", data_path)
    df = pd.read_csv(data_path)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    if "SalePrice" not in df.columns:
        raise ValueError("Target column 'SalePrice' not found in dataset.")
    X = df.drop(columns=["SalePrice"])
    y = df["SalePrice"].astype(float)
    logger.info("Loaded raw features shape=%s, target len=%d", X.shape, len(y))
    return X, y


def build_model_pipeline(
    estimator: Any,
    *,
    scale: bool,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> Pipeline:
    """Create an end-to-end leak-free Scikit-Learn Pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_cols),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )

    steps: list[tuple[str, Any]] = [
        ("imputer", AmesImputer()),
        ("features", FeatureEngineer()),
        ("preprocessor", preprocessor),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps=steps)


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float | None]:
    """Compute regression metrics (MAE, RMSE, R2, MAPE) safely."""
    if not np.all(np.isfinite(y_pred)):
        return {"mae": None, "rmse": None, "r2": None, "mape": None}

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred))

    # Guard against extreme numerical blow-ups in JSON serialization.
    if any(abs(val) > 1e12 or not np.isfinite(val) for val in (mae, rmse, r2, mape)):
        return {"mae": None, "rmse": None, "r2": None, "mape": None}

    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


def build_feature_metadata(X_train: pd.DataFrame) -> dict[str, Any]:
    """Extract training-only feature schema, bounds, categories, and defaults."""
    none_set = set(NONE_MEANS_ABSENT)
    features_meta: dict[str, Any] = {}

    for col in X_train.columns:
        python_name = ALIAS_TO_PYTHON.get(col, col)
        is_required = col in REQUIRED_FIELDS
        section = FEATURE_SECTIONS.get(col, "Localisation & vente")

        if col in none_set or not pd.api.types.is_numeric_dtype(X_train[col]):
            series = X_train[col].dropna().astype(str)
            categories = sorted(series.unique().tolist())
            if col in none_set:
                default_val: Any = "None"
                if "None" not in categories:
                    categories = ["None"] + categories
            else:
                modes = series.mode()
                default_val = str(modes.iloc[0]) if not modes.empty else (categories[0] if categories else "None")

            features_meta[col] = {
                "name": col,
                "alias": col,
                "python_name": python_name,
                "kind": "categorical",
                "dtype": "str",
                "required": is_required,
                "section": section,
                "default": default_val,
                "categories": categories,
            }
        else:
            series = pd.to_numeric(X_train[col], errors="coerce").dropna()
            is_int_col = pd.api.types.is_integer_dtype(X_train[col])
            median_val = float(series.median()) if not series.empty else 0.0
            raw_min = float(series.min()) if not series.empty else 0.0
            raw_max = float(series.max()) if not series.empty else 0.0
            if col in DOMAIN_BOUNDS:
                bound_min, bound_max = DOMAIN_BOUNDS[col]
            else:
                bound_min, bound_max = raw_min, raw_max

            default_num: int | float = int(round(median_val)) if is_int_col else round(median_val, 2)
            features_meta[col] = {
                "name": col,
                "alias": col,
                "python_name": python_name,
                "kind": "numeric",
                "dtype": "int" if is_int_col else "float",
                "required": is_required,
                "section": section,
                "default": default_num,
                "median": round(median_val, 4),
                "min": int(bound_min) if is_int_col else round(bound_min, 2),
                "max": int(bound_max) if is_int_col else round(bound_max, 2),
            }

    return {
        "raw_columns": list(X_train.columns),
        "required_fields": list(REQUIRED_FIELDS),
        "none_means_absent": list(NONE_MEANS_ABSENT),
        "engineered_features": list(ENGINEERED_FEATURES),
        "features": features_meta,
    }


def extract_feature_importances(pipeline: Pipeline, top_n: int = 15) -> list[dict[str, Any]]:
    """Extract top-N feature importances from the fitted final estimator when supported."""
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    if not hasattr(model, "feature_importances_"):
        return []

    raw_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "") for name in raw_names
    ]
    importances = model.feature_importances_
    pairs = sorted(
        zip(clean_names, importances),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:top_n]
    return [
        {"feature": feat, "importance": round(float(imp), 6)}
        for feat, imp in pairs
    ]


def log_deviation_report(results: list[dict[str, Any]]) -> None:
    """Log a comparison between reproduced metrics and notebook/context reference values."""
    logger.info("=== Deviation Report vs Notebook/Context Reference ===")
    for entry in results:
        name = entry["name"]
        ref = CONTEXT_REFERENCE_METRICS.get(name, {})
        if entry["status"] != "ok" or ref.get("r2") is None or entry["r2"] is None:
            logger.info(
                "%-26s | status=%-8s | notes=%s",
                name,
                entry["status"],
                entry["notes"],
            )
            continue

        delta_r2 = entry["r2"] - float(ref["r2"])
        delta_rmse = entry["rmse"] - float(ref["rmse"])
        delta_mae = entry["mae"] - float(ref["mae"])
        logger.info(
            "%-26s | MAE=%.1f (ref %.0f, d=%.1f) | RMSE=%.1f (ref %.0f, d=%.1f) | R2=%.4f (ref %.4f, d=%+.4f)",
            name,
            entry["mae"],
            ref["mae"],
            delta_mae,
            entry["rmse"],
            ref["rmse"],
            delta_rmse,
            entry["r2"],
            ref["r2"],
            delta_r2,
        )


def run_training() -> int:
    """Execute full training, evaluation, comparison, and artifact serialization."""
    set_global_seeds(RANDOM_STATE)
    artifacts_dir = get_artifacts_dir()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_raw_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    logger.info("Split sizes: train=%d, test=%d", len(X_train), len(X_test))

    raw_numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    raw_categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    all_numeric_cols = raw_numeric_cols + list(ENGINEERED_FEATURES)

    model_specs: list[tuple[str, Any, bool]] = [
        ("Linear Regression", LinearRegression(), True),
        ("Ridge", Ridge(alpha=1.0, random_state=RANDOM_STATE), True),
        ("Lasso", Lasso(alpha=0.1, random_state=RANDOM_STATE, max_iter=10000), True),
        ("Decision Tree", DecisionTreeRegressor(max_depth=10, random_state=RANDOM_STATE), False),
        (
            "Random Forest",
            RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
            False,
        ),
        ("KNN (k=5)", KNeighborsRegressor(n_neighbors=5, n_jobs=-1), True),
        (
            "Gradient Boosting",
            GradientBoostingRegressor(n_estimators=200, random_state=RANDOM_STATE),
            False,
        ),
    ]

    trained_pipelines: dict[str, Pipeline] = {}
    results: list[dict[str, Any]] = []

    for name, estimator, scale in model_specs:
        logger.info("Training %s (scaled=%s)...", name, scale)
        pipe = build_model_pipeline(
            estimator,
            scale=scale,
            numeric_cols=all_numeric_cols,
            categorical_cols=raw_categorical_cols,
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred)

        is_unstable = (
            name == "Linear Regression"
            or metrics["r2"] is None
            or metrics["r2"] < 0.3
            or (metrics["rmse"] is not None and metrics["rmse"] > 100000.0)
        )
        status = "unstable" if is_unstable else "ok"
        notes = (
            "Instable en raison de la multicolinéarité sur les 255+ colonnes one-hot et variables dérivées."
            if status == "unstable"
            else (
                "RMSE élevé (outlier d'échelle) dû à la pénalité L1 faible (alpha=0.1) face à la multicolinéarité."
                if name == "Lasso"
                else "Entraîné et évalué sur le jeu de test (random_state=42)."
            )
        )

        trained_pipelines[name] = pipe
        results.append(
            {
                "name": name,
                "mae": round(metrics["mae"], 2) if metrics["mae"] is not None else None,
                "rmse": round(metrics["rmse"], 2) if metrics["rmse"] is not None else None,
                "r2": round(metrics["r2"], 6) if metrics["r2"] is not None else None,
                "mape": round(metrics["mape"], 6) if metrics["mape"] is not None else None,
                "status": status,
                "scaled": scale,
                "notes": notes,
            }
        )

    # Tuned Gradient Boosting via GridSearchCV (identical parameter grid to notebook 03).
    logger.info("Running GridSearchCV for Gradient Boosting (Tuned)...")
    gb_base_pipe = build_model_pipeline(
        GradientBoostingRegressor(random_state=RANDOM_STATE),
        scale=False,
        numeric_cols=all_numeric_cols,
        categorical_cols=raw_categorical_cols,
    )
    param_grid = {
        "model__n_estimators": [200, 300],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [3, 5],
    }
    grid = GridSearchCV(
        gb_base_pipe,
        param_grid=param_grid,
        cv=3,
        scoring="r2",
        n_jobs=1,
        verbose=1,
    )
    grid.fit(X_train, y_train)
    best_tuned_params = {
        k.replace("model__", ""): v for k, v in grid.best_params_.items()
    }
    logger.info(
        "GridSearchCV best params=%s | CV R2=%.4f",
        best_tuned_params,
        grid.best_score_,
    )

    tuned_pipe: Pipeline = grid.best_estimator_
    y_pred_tuned = tuned_pipe.predict(X_test)
    tuned_metrics = evaluate_predictions(y_test, y_pred_tuned)
    trained_pipelines["Gradient Boosting (Tuned)"] = tuned_pipe
    results.append(
        {
            "name": "Gradient Boosting (Tuned)",
            "mae": round(tuned_metrics["mae"], 2) if tuned_metrics["mae"] is not None else None,
            "rmse": round(tuned_metrics["rmse"], 2) if tuned_metrics["rmse"] is not None else None,
            "r2": round(tuned_metrics["r2"], 6) if tuned_metrics["r2"] is not None else None,
            "mape": round(tuned_metrics["mape"], 6) if tuned_metrics["mape"] is not None else None,
            "status": "ok",
            "scaled": False,
            "notes": f"GridSearchCV (cv=3) params={best_tuned_params}, CV R²={grid.best_score_:.4f}.",
        }
    )

    # Sort models by R2 descending (unstable models at the bottom).
    results.sort(
        key=lambda r: (
            1 if r["status"] == "ok" else 0,
            r["r2"] if r["r2"] is not None else float("-inf"),
        ),
        reverse=True,
    )

    log_deviation_report(results)

    stable_models = [r for r in results if r["status"] == "ok" and r["r2"] is not None]
    if not stable_models:
        raise RuntimeError("No stable model succeeded during training.")

    best_entry = max(
        stable_models,
        key=lambda r: (float(r["r2"]), -float(r["rmse"])),
    )
    best_name = str(best_entry["name"])
    best_pipeline = trained_pipelines[best_name]
    logger.info(
        "Selected best model: '%s' (R2=%.4f, RMSE=%.2f, MAE=%.2f)",
        best_name,
        best_entry["r2"],
        best_entry["rmse"],
        best_entry["mae"],
    )

    # Check tolerance against context reference for the best model.
    best_ref_r2 = CONTEXT_REFERENCE_METRICS.get(best_name, {}).get("r2")
    if best_ref_r2 is not None and abs(float(best_entry["r2"]) - float(best_ref_r2)) > 0.005:
        logger.warning(
            "Best model R2 deviation exceeds 0.005: got %.4f vs ref %.4f",
            best_entry["r2"],
            best_ref_r2,
        )

    # Save serialized pipeline.
    pipeline_path = artifacts_dir / "house_price_pipeline.joblib"
    joblib.dump(best_pipeline, pipeline_path)
    logger.info("Saved production pipeline -> %s", pipeline_path)

    # Save model_comparison.json.
    comparison_payload = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "selection_criterion": "Highest test R² (with lowest test RMSE tie-breaker) among stable models",
            "best_model": best_name,
            "best_model_mae": best_entry["mae"],
            "best_model_rmse": best_entry["rmse"],
            "best_model_r2": best_entry["r2"],
            "best_model_mape": best_entry["mape"],
            "tuned_best_params": best_tuned_params,
            "tuned_cv_r2": round(float(grid.best_score_), 4),
        },
        "models": results,
    }
    comparison_path = artifacts_dir / "model_comparison.json"
    with comparison_path.open("w", encoding="utf-8") as fh:
        json.dump(comparison_payload, fh, indent=2, ensure_ascii=False)
    logger.info("Saved model comparison -> %s", comparison_path)

    # Save feature_metadata.json.
    metadata_payload = build_feature_metadata(X_train)
    metadata_path = artifacts_dir / "feature_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata_payload, fh, indent=2, ensure_ascii=False)
    logger.info("Saved feature metadata -> %s", metadata_path)

    # Save feature_importances.json (top 15).
    top_importances = extract_feature_importances(best_pipeline, top_n=15)
    if top_importances:
        importances_path = artifacts_dir / "feature_importances.json"
        with importances_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "model_name": best_name,
                    "top_n": len(top_importances),
                    "importances": top_importances,
                },
                fh,
                indent=2,
                ensure_ascii=False,
            )
        logger.info("Saved top %d feature importances -> %s", len(top_importances), importances_path)

    return 0


def main() -> int:
    """CLI entry point for training."""
    try:
        return run_training()
    except Exception:
        logger.exception("Training failed with an unhandled error.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
