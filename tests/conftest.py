"""Shared test fixtures.

Creates synthetic model artifacts in a temp directory so that tests
can run without MIMIC-IV data or a real export step.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.serving.app import create_app
from src.serving.config import Settings
from src.serving.preprocessing import ServingPreprocessor


# --- Synthetic data constants ------------------------------------------------

SYNTH_TARGET = "readmission_30d"
SYNTH_MODEL_TYPE = "xgboost"
SYNTH_ANON_LEVEL = "none"
SYNTH_FEATURES = ["Albumin", "Creatinine", "Hemoglobin", "Glucose", "Sodium"]
SYNTH_KEY = f"{SYNTH_TARGET}__{SYNTH_MODEL_TYPE}__{SYNTH_ANON_LEVEL}"


def _create_synthetic_artifact(artifact_dir: Path) -> None:
    """Train a tiny model on random data and serialise it."""
    rng = np.random.RandomState(42)
    n = 200
    X = pd.DataFrame(rng.randn(n, len(SYNTH_FEATURES)), columns=SYNTH_FEATURES)
    y = pd.Series(rng.randint(0, 2, n))

    # Train a small GradientBoosting (compatible with predict_proba)
    model = GradientBoostingClassifier(n_estimators=10, max_depth=2, random_state=42)
    model.fit(X, y)

    # Build a fitted ServingPreprocessor
    sp = ServingPreprocessor()
    sp.imputer = SimpleImputer(strategy="median")
    sp.imputer.fit(X)
    sp.outlier_bounds = {
        col: {"lower": float(X[col].quantile(0.01)), "upper": float(X[col].quantile(0.99))}
        for col in SYNTH_FEATURES
    }
    sp.scaler = None
    sp.label_encoders = {}
    sp.numeric_columns = list(SYNTH_FEATURES)
    sp.categorical_columns = []
    sp.feature_columns = list(SYNTH_FEATURES)

    # Serialise
    out = artifact_dir / SYNTH_KEY
    out.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, out / "model.joblib")
    sp.save(out / "preprocessor.joblib")

    metadata = {
        "target": SYNTH_TARGET,
        "model_type": SYNTH_MODEL_TYPE,
        "anonymisation_level": SYNTH_ANON_LEVEL,
        "environment_name": "labs_core",
        "feature_names": SYNTH_FEATURES,
        "feature_count": len(SYNTH_FEATURES),
        "training_metrics": {"auc_roc": 0.75, "f1_score": 0.60},
        "training_rows": n,
        "artifact_version": "1.0.0-test",
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


# --- Fixtures ----------------------------------------------------------------

@pytest.fixture(scope="session")
def artifacts_dir(tmp_path_factory):
    """Session-scoped temp directory with one synthetic artifact."""
    d = tmp_path_factory.mktemp("artifacts")
    _create_synthetic_artifact(d)
    return d


@pytest.fixture(scope="session")
def app(artifacts_dir):
    """FastAPI app wired to the synthetic artifact directory."""
    settings = Settings(
        artifacts_dir=str(artifacts_dir),
        log_level="WARNING",
        environment="test",
    )
    return create_app(settings)


@pytest.fixture()
def client(app):
    """HTTPX TestClient for the app."""
    from starlette.testclient import TestClient
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def sample_request():
    """A valid prediction request body matching the synthetic artifact."""
    return {
        "target": SYNTH_TARGET,
        "model_type": SYNTH_MODEL_TYPE,
        "anonymisation_level": SYNTH_ANON_LEVEL,
        "features": {
            "Albumin": 3.5,
            "Creatinine": 1.2,
            "Hemoglobin": 12.0,
            "Glucose": 100.0,
            "Sodium": 140.0,
        },
    }
