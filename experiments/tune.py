#!/usr/bin/env python3
"""
Baseline hyperparameter tuning.

Tunes each model ONCE on the un-anonymised ('none') baseline, then those
hyperparameters are locked and used across ALL anonymisation levels and targets.

Rationale (methodology): tuning per (target x level) would confound the privacy
comparison — you could not tell whether an AUC change came from anonymisation or
from re-tuning. Tuning once on clean data, then holding fixed, keeps the
comparison clean while still using well-chosen model settings.

Grid search is 5-fold CV on the tuning target's baseline data, scored by AUC-ROC.

Usage:
    python3 experiments/tune.py                      # default target
    python3 experiments/tune.py --target label_mortality

Prints the best hyperparameters per model (paste into config/models.yaml).
"""

import sys
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder

from src.data.environments import assemble
from src.data.preprocessor import Preprocessor

logging.basicConfig(level=logging.WARNING)

# Tuning target: readmission is the hardest target (lowest baseline AUC), so
# gains there are the most meaningful; it uses the core labs environment.
DEFAULT_TARGET = "readmission_30d"

# Grids kept modest so tuning finishes in ~30 min.
GRIDS = {
    "logistic_regression": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "penalty": ["l2"],
        "class_weight": ["balanced"],
        "max_iter": [1000],
    },
    "random_forest": {
        "n_estimators": [100, 300],
        "max_depth": [8, 12, 20, None],
        "min_samples_leaf": [1, 5],
        "class_weight": ["balanced"],
    },
    "xgboost": {
        "n_estimators": [200, 400],
        "learning_rate": [0.03, 0.1],
        "max_depth": [4, 6, 8],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
    },
}


def _prep(target):
    """Assemble + preprocess + encode the baseline ('none') data for tuning."""
    env = assemble(target)
    df = env.df
    pp = Preprocessor(imputation_method="knn", outlier_percentiles=(1, 99))
    df = pp.impute(df, target_col=target)
    df = pp.handle_outliers(df)
    for c in df.columns:
        if c in (target, "subject_id"):
            continue
        import pandas as pd
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = LabelEncoder().fit_transform(df[c].astype(str))
    feat = [c for c in df.columns if c not in ("subject_id", target)]
    X = df[feat].select_dtypes(include=[np.number]).values.astype(float)
    y = df[target].values.astype(int)
    return X, y


def tune_model(name, X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    if name == "logistic_regression":
        Xs = StandardScaler().fit_transform(X)
        gs = GridSearchCV(LogisticRegression(random_state=42), GRIDS[name],
                          scoring="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(Xs, y)
    elif name == "random_forest":
        gs = GridSearchCV(RandomForestClassifier(random_state=42), GRIDS[name],
                          scoring="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(X, y)
    elif name == "xgboost":
        from xgboost import XGBClassifier
        n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
        spw = n_neg / n_pos if n_pos else 1.0
        gs = GridSearchCV(
            XGBClassifier(random_state=42, scale_pos_weight=spw, eval_metric="logloss"),
            GRIDS[name], scoring="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(X, y)
    else:
        raise ValueError(name)

    return gs.best_params_, gs.best_score_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=DEFAULT_TARGET)
    args = ap.parse_args()

    print(f"\nTuning on baseline ('none' level) of target: {args.target}", flush=True)
    print("Preparing data...", flush=True)
    X, y = _prep(args.target)
    print(f"  X={X.shape}, prevalence={y.mean():.3f}\n", flush=True)

    results = {}
    for name in ["logistic_regression", "random_forest", "xgboost"]:
        print(f"Tuning {name} ...", flush=True)
        best, score = tune_model(name, X, y)
        results[name] = (best, score)
        print(f"  BEST AUC (5-fold CV): {score:.4f}")
        print(f"  BEST PARAMS: {best}\n", flush=True)

    print("=" * 60)
    print("SUMMARY (paste into config/models.yaml):")
    for name, (best, score) in results.items():
        print(f"  {name}: AUC={score:.4f}  {best}")
    print("MLP: grid search skipped (expensive); current architecture kept.")
    print("=" * 60)


if __name__ == "__main__":
    main()
