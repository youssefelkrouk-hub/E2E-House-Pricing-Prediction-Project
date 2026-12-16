"""FastAPI application serving the Ames Housing Scikit-Learn prediction pipeline."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware

from app.input_builder import (
    build_input_dataframe,
    get_artifacts_dir,
    get_model_path,
    load_feature_metadata,
)
from app.schemas import HealthResponse, HouseFeatures, PredictionResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("app.main")


def _load_model_info(artifacts_dir: Path) -> tuple[str, str]:
    """Read best model name and version metadata from `model_comparison.json` if present."""
    comparison_path = artifacts_dir / "model_comparison.json"
    if not comparison_path.exists():
        return "Gradient Boosting", "1.0.0"

    try:
        with comparison_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        meta = data.get("metadata", {})
        model_name = str(meta.get("best_model") or "Gradient Boosting")
        sk_ver = meta.get("scikit_learn_version", "unknown")
        generated_at = str(meta.get("generated_at", ""))[:19]
        version = f"sklearn-{sk_ver}" + (f"@{generated_at}" if generated_at else "")
        return model_name, version
    except Exception as exc:
        logger.warning("Could not parse model_comparison.json: %s", exc)
        return "Gradient Boosting", "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the serialized Scikit-Learn pipeline and metadata once at startup."""
    model_path = get_model_path()
    artifacts_dir = model_path.parent if os.getenv("MODEL_PATH") else get_artifacts_dir()

    app.state.pipeline = None
    app.state.expected_columns = None
    app.state.defaults = {}
    app.state.model_name = None
    app.state.model_version = None
    app.state.load_error = None

    if not model_path.exists():
        msg = (
            f"Model artifact not found at '{model_path}'. "
            "Run `python train.py` to train and export the pipeline."
        )
        logger.error(msg)
        app.state.load_error = msg
        yield
        return

    try:
        logger.info("Loading pipeline from %s", model_path)
        pipeline = joblib.load(model_path)
        app.state.pipeline = pipeline

        metadata_path = artifacts_dir / "feature_metadata.json"
        if metadata_path.exists():
            meta = load_feature_metadata(metadata_path)
            app.state.expected_columns = meta.get("raw_columns")
            app.state.defaults = {
                col: info.get("default")
                for col, info in meta.get("features", {}).items()
            }
        elif hasattr(pipeline, "named_steps") and "imputer" in pipeline.named_steps:
            imputer = pipeline.named_steps["imputer"]
            app.state.expected_columns = getattr(imputer, "expected_columns_", None)

        model_name, model_version = _load_model_info(artifacts_dir)
        app.state.model_name = model_name
        app.state.model_version = model_version
        logger.info("Model loaded successfully: %s (%s)", model_name, model_version)
    except Exception as exc:
        msg = f"Failed to load model artifact from '{model_path}': {exc}"
        logger.exception(msg)
        app.state.pipeline = None
        app.state.load_error = msg

    yield

    logger.info("Shutting down House Price Prediction API.")


def _parse_cors_origins() -> list[str]:
    """Read allowed CORS origins from the `CORS_ORIGINS` environment variable."""
    raw = os.getenv("CORS_ORIGINS", "*")
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]


app = FastAPI(
    title="Ames House Price Prediction API",
    description="Scikit-Learn ML pipeline exposed via FastAPI for Ames residential property valuation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check(request: Request) -> HealthResponse:
    """Return service health and whether the prediction pipeline is loaded."""
    model_loaded = getattr(request.app.state, "pipeline", None) is not None
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_name=getattr(request.app.state, "model_name", None),
        model_version=getattr(request.app.state, "model_version", None),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_price(features: HouseFeatures, request: Request) -> PredictionResponse:
    """Predict residential sale price in USD from validated property features."""
    pipeline: Any = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        detail = getattr(
            request.app.state,
            "load_error",
            "Prediction model is not loaded. Run `python train.py` first.",
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )

    try:
        payload = features.model_dump(by_alias=True)
        expected_columns = getattr(request.app.state, "expected_columns", None)
        defaults = getattr(request.app.state, "defaults", None)
        input_df = build_input_dataframe(
            payload,
            expected_columns=expected_columns,
            defaults=defaults,
        )
        prediction = float(pipeline.predict(input_df)[0])
        if not (prediction == prediction):  # NaN guard
            raise ValueError("Model produced NaN prediction.")

        return PredictionResponse(
            predicted_price=round(prediction, 2),
            currency="USD",
            model_name=str(getattr(request.app.state, "model_name", "Gradient Boosting")),
            model_version=str(getattr(request.app.state, "model_version", "1.0.0")),
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unhandled error during prediction inference.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while generating the prediction.",
        )
