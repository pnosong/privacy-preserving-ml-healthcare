"""
Serving-side preprocessor.

Replicates the thesis preprocessing (imputation, outlier capping, categorical
encoding, scaling) but uses SimpleImputer instead of KNNImputer so that the
serialised artifact is small enough for a 256 MB container.

Usage:
    # At export time (with training data):
    sp = ServingPreprocessor()
    sp.fit(df, target_col="label_sepsis")
    df_processed = sp.transform(df)
    sp.save("artifacts/label_sepsis__xgboost__none/preprocessor.joblib")

    # At inference time (single-row or batch):
    sp = ServingPreprocessor.load("artifacts/.../preprocessor.joblib")
    df_processed = sp.transform(raw_df)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class ServingPreprocessor:
    """Self-contained preprocessing pipeline for inference."""

    # Fitted state (populated by fit())
    imputer: Optional[SimpleImputer] = None
    outlier_bounds: Dict[str, Dict[str, float]] = field(default_factory=dict)
    label_encoders: Dict[str, LabelEncoder] = field(default_factory=dict)
    scaler: Optional[StandardScaler] = None
    numeric_columns: List[str] = field(default_factory=list)
    categorical_columns: List[str] = field(default_factory=list)
    feature_columns: List[str] = field(default_factory=list)

    # Config
    outlier_percentiles: tuple = (1, 99)

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str,
        needs_scaling: bool = False,
    ) -> "ServingPreprocessor":
        """Fit all preprocessing steps on training data.

        Args:
            df: Training data (features + target).
            target_col: Name of the target column to exclude from preprocessing.
            needs_scaling: Whether to fit a StandardScaler (for LR, MLP, TabNet).
        """
        # Separate target
        exclude = {target_col, "subject_id"}
        feature_df = df.drop(columns=[c for c in exclude if c in df.columns])

        # Identify column types
        self.numeric_columns = feature_df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = [
            c for c in feature_df.columns
            if c not in self.numeric_columns
        ]

        # 1. Fit SimpleImputer on numeric columns
        if self.numeric_columns:
            self.imputer = SimpleImputer(strategy="median")
            self.imputer.fit(feature_df[self.numeric_columns])

        # 2. Compute outlier bounds (1st–99th percentile)
        self.outlier_bounds = {}
        for col in self.numeric_columns:
            lower = feature_df[col].quantile(self.outlier_percentiles[0] / 100)
            upper = feature_df[col].quantile(self.outlier_percentiles[1] / 100)
            if lower < upper:
                self.outlier_bounds[col] = {"lower": float(lower), "upper": float(upper)}

        # 3. Fit LabelEncoders for categorical columns
        self.label_encoders = {}
        for col in self.categorical_columns:
            le = LabelEncoder()
            le.fit(feature_df[col].fillna("Unknown").astype(str))
            self.label_encoders[col] = le

        # 4. Fit StandardScaler on the fully preprocessed numerics (if needed)
        if needs_scaling and self.numeric_columns:
            # Apply imputation + capping first, then fit scaler
            imputed = pd.DataFrame(
                self.imputer.transform(feature_df[self.numeric_columns]),
                columns=self.numeric_columns,
                index=feature_df.index,
            )
            for col, bounds in self.outlier_bounds.items():
                if col in imputed.columns:
                    imputed[col] = imputed[col].clip(
                        lower=bounds["lower"], upper=bounds["upper"]
                    )
            self.scaler = StandardScaler()
            self.scaler.fit(imputed)

        # Store the final ordered feature columns
        self.feature_columns = self.numeric_columns + self.categorical_columns

        logger.info(
            f"ServingPreprocessor fitted: {len(self.numeric_columns)} numeric, "
            f"{len(self.categorical_columns)} categorical, "
            f"scaling={'yes' if self.scaler else 'no'}"
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted preprocessing to new data.

        Accepts a DataFrame with any subset of feature_columns.
        Missing columns are filled with NaN (handled by the imputer for numerics).
        Extra columns not in feature_columns are ignored.
        """
        # Build a DataFrame aligned to the expected feature columns
        out = pd.DataFrame(index=df.index)
        for col in self.feature_columns:
            if col in df.columns:
                out[col] = df[col].values
            else:
                out[col] = np.nan

        # 1. Impute numeric columns
        if self.imputer is not None and self.numeric_columns:
            present_num = [c for c in self.numeric_columns if c in out.columns]
            out[present_num] = self.imputer.transform(out[present_num])

        # 2. Cap outliers
        for col, bounds in self.outlier_bounds.items():
            if col in out.columns:
                out[col] = out[col].clip(lower=bounds["lower"], upper=bounds["upper"])

        # 3. Encode categoricals
        for col, le in self.label_encoders.items():
            if col in out.columns:
                values = out[col].fillna("Unknown").astype(str)
                # Handle unseen categories: map to the most frequent class
                known = set(le.classes_)
                values = values.map(lambda v: v if v in known else le.classes_[0])
                out[col] = le.transform(values)

        # 4. Scale (if scaler was fitted)
        if self.scaler is not None and self.numeric_columns:
            present_num = [c for c in self.numeric_columns if c in out.columns]
            out[present_num] = self.scaler.transform(out[present_num])

        return out

    def save(self, path: str | Path) -> None:
        """Serialise to disk."""
        path = Path(path)
        state = {
            "imputer": self.imputer,
            "outlier_bounds": self.outlier_bounds,
            "label_encoders": self.label_encoders,
            "scaler": self.scaler,
            "numeric_columns": self.numeric_columns,
            "categorical_columns": self.categorical_columns,
            "feature_columns": self.feature_columns,
            "outlier_percentiles": self.outlier_percentiles,
        }
        joblib.dump(state, path)
        logger.info(f"ServingPreprocessor saved to {path}")

    @classmethod
    def load(cls, path: str | Path) -> "ServingPreprocessor":
        """Load from disk."""
        state = joblib.load(path)
        sp = cls()
        sp.imputer = state["imputer"]
        sp.outlier_bounds = state["outlier_bounds"]
        sp.label_encoders = state["label_encoders"]
        sp.scaler = state["scaler"]
        sp.numeric_columns = state["numeric_columns"]
        sp.categorical_columns = state["categorical_columns"]
        sp.feature_columns = state["feature_columns"]
        sp.outlier_percentiles = state.get("outlier_percentiles", (1, 99))
        return sp
