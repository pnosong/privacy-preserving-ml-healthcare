"""Pydantic request / response models for the serving API."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, field_validator

# All 13 registered targets from src/data/environments.py SPECS registry.
VALID_TARGETS = [
    "label_sepsis", "label_heart_failure", "label_diabetes",
    "label_pneumonia", "label_aki", "label_mortality", "label_los_7d",
    "label_icu_transfer", "label_nonhome_discharge",
    "label_emergency_admission", "label_prolonged_stay",
    "label_hospice_or_death", "readmission_30d",
]

VALID_MODEL_TYPES = [
    "xgboost", "logistic_regression", "random_forest", "mlp",
]

VALID_ANON_LEVELS = [
    "none", "pseudonym_only", "k_anonymity",
    "l_diversity", "t_closeness", "differential_privacy",
]


# ---- Request ----------------------------------------------------------------

class PredictRequest(BaseModel):
    """Prediction request body."""

    target: str
    model_type: str = "xgboost"
    anonymisation_level: str = "none"
    features: Dict[str, Any]

    @field_validator("target")
    @classmethod
    def validate_target(cls, v: str) -> str:
        if v not in VALID_TARGETS:
            raise ValueError(
                f"Unknown target '{v}'. Valid targets: {VALID_TARGETS}"
            )
        return v

    @field_validator("model_type")
    @classmethod
    def validate_model_type(cls, v: str) -> str:
        if v not in VALID_MODEL_TYPES:
            raise ValueError(
                f"Unknown model_type '{v}'. Valid: {VALID_MODEL_TYPES}"
            )
        return v

    @field_validator("anonymisation_level")
    @classmethod
    def validate_anon_level(cls, v: str) -> str:
        if v not in VALID_ANON_LEVELS:
            raise ValueError(
                f"Unknown anonymisation_level '{v}'. Valid: {VALID_ANON_LEVELS}"
            )
        return v


# ---- Responses ---------------------------------------------------------------

class PredictResponse(BaseModel):
    prediction: int
    probability: float
    model_version: str
    target: str
    model_type: str
    anonymisation_level: str
    request_id: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float


class ModelInfo(BaseModel):
    target: str
    model_type: str
    anonymisation_level: str
    environment_name: str
    feature_count: int
    auc_roc: Optional[float] = None


class ModelsResponse(BaseModel):
    models: List[ModelInfo]
    total: int
