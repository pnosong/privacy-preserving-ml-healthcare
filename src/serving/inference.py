"""
Inference pipeline: raw features -> preprocessor -> model -> prediction.

Stateless — all state lives in the LoadedModel object from the registry.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.serving.model_registry import LoadedModel

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    prediction: int
    probability: float
    latency_ms: float


def predict(raw_features: Dict[str, Any], loaded_model: LoadedModel) -> PredictionResult:
    """Run a single prediction through the full serving pipeline.

    1. Build a one-row DataFrame from the raw feature dict.
    2. Align columns to the model's expected feature order.
    3. Apply the fitted preprocessor (impute → cap → encode → scale).
    4. Call model.predict_proba() / predict().
    5. Return PredictionResult.
    """
    t0 = time.perf_counter()

    # 1. Build single-row DataFrame
    df = pd.DataFrame([raw_features])

    # 2. Preprocessor handles alignment, imputation, capping, encoding, scaling
    df_processed = loaded_model.preprocessor.transform(df)

    # 3. Predict
    proba = loaded_model.model.predict_proba(df_processed)
    probability = float(proba[0, 1])
    prediction = int(probability >= 0.5)

    latency_ms = (time.perf_counter() - t0) * 1000

    return PredictionResult(
        prediction=prediction,
        probability=round(probability, 6),
        latency_ms=round(latency_ms, 2),
    )
