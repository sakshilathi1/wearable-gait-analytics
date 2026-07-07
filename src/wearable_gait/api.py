from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from wearable_gait.config import MODELS_DIR, PipelineConfig
from wearable_gait.features import extract_features_from_window
from wearable_gait.signal_quality import quality_flags


class SensorWindowRequest(BaseModel):
    sampling_rate_hz: int = Field(default=50, ge=1)
    channels: list[str]
    window: list[list[float]]


class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float | None
    probabilities: dict[str, float] | None
    signal_quality: dict[str, Any]


app = FastAPI(title="Wearable Gait Analytics API", version="0.1.0")


def load_model_artifacts():
    model_path = MODELS_DIR / "baseline_best.joblib"
    feature_path = MODELS_DIR / "baseline_feature_columns.json"
    if not model_path.exists() or not feature_path.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Train a baseline model first with python -m wearable_gait.train_baselines."
        )
    model = joblib.load(model_path)
    feature_cols = json.loads(feature_path.read_text(encoding="utf-8"))
    return model, feature_cols


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: SensorWindowRequest):
    try:
        model, feature_cols = load_model_artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    window = np.asarray(payload.window, dtype=float)
    if window.ndim != 2:
        raise HTTPException(status_code=400, detail="window must be a 2D list of samples x channels")
    if window.shape[1] != len(payload.channels):
        raise HTTPException(status_code=400, detail="number of channels must match window width")

    feats = extract_features_from_window(window, payload.channels, payload.sampling_rate_hz)
    X = np.asarray([[feats.get(col, 0.0) for col in feature_cols]], dtype=float)
    pred = model.predict(X)[0]
    probs = None
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        classes = [str(c) for c in model.classes_]
        probs = {cls: float(p) for cls, p in zip(classes, proba)}
        confidence = float(np.max(proba))
    return PredictionResponse(
        predicted_class=str(pred),
        confidence=confidence,
        probabilities=probs,
        signal_quality=quality_flags(window, payload.channels),
    )
