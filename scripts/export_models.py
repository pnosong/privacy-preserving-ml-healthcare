#!/usr/bin/env python3
"""
Export trained model artifacts for the serving layer.

Reuses the existing thesis pipeline (environments, preprocessor, trainer,
anonymisation engine) to train models and serialise them as self-contained
artifacts.  Each artifact directory contains:

    model.joblib          (or model.pt for MLP)
    preprocessor.joblib   (fitted ServingPreprocessor)
    metadata.json         (feature schema, training metrics, provenance)

Usage:
    # Export XGBoost for all 13 targets at all 6 anonymisation levels (78 artifacts):
    python scripts/export_models.py

    # Export specific targets / levels / models:
    python scripts/export_models.py \\
        --targets label_sepsis label_mortality \\
        --levels none k_anonymity \\
        --models xgboost random_forest

    # Quick smoke test (1 target, 1 level):
    python scripts/export_models.py --smoke

Requires MIMIC-IV data (the preprocessed CSV + raw origin tables).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

# Ensure the project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import yaml

from src.core.types import AnonymisationLevel
from src.data.environments import SPECS, assemble, get_spec
from src.models.trainer import ModelTrainer
from src.privacy.anonymisation_engine import apply_anonymisation, resolve_params
from src.privacy.identifier import IdentifierClassifier
from src.serving.preprocessing import ServingPreprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger("export")

_NEEDS_SCALING = {"logistic_regression", "mlp", "tabnet"}

ALL_TARGETS = list(SPECS.keys())
ALL_LEVELS = [lvl.value for lvl in AnonymisationLevel]
DEFAULT_MODELS = ["xgboost"]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def load_model_configs() -> Dict[str, Dict[str, Any]]:
    with open(PROJECT_ROOT / "config" / "models.yaml") as f:
        return yaml.safe_load(f)["models"]


def export_one(
    target: str,
    model_type: str,
    anon_level: str,
    model_configs: Dict[str, Dict[str, Any]],
    output_dir: Path,
) -> None:
    """Train and serialise a single model artifact."""
    key = f"{target}__{model_type}__{anon_level}"
    artifact_dir = output_dir / key

    if (artifact_dir / "metadata.json").exists():
        logger.info(f"SKIP {key} (already exported)")
        return

    t0 = time.time()
    logger.info(f"{'='*70}")
    logger.info(f"EXPORTING: {key}")
    logger.info(f"{'='*70}")

    # 1. Assemble data for this target
    env_spec = get_spec(target)
    assembled = assemble(target)
    df = assembled.df

    # 2. Fit ServingPreprocessor (median imputer, not KNN)
    serving_pp = ServingPreprocessor()
    serving_pp.fit(
        df,
        target_col=target,
        needs_scaling=(model_type in _NEEDS_SCALING),
    )

    # 3. Apply preprocessing (impute + cap outliers) for training
    #    We re-transform the full df to get a preprocessed version for training.
    target_series = df[target].copy()
    subject_ids = df["subject_id"].copy() if "subject_id" in df.columns else None
    df_processed = serving_pp.transform(df)
    df_processed[target] = target_series.values
    if subject_ids is not None:
        df_processed["subject_id"] = subject_ids.values

    # 4. Build identifier schema + apply anonymisation
    schema = {
        "direct_identifiers": ["subject_id"],
        "quasi_identifiers": assembled.quasi_ids,
        "regular_features": [],
        "target": [target],
    }
    classifier = IdentifierClassifier(schema)
    quasi_ids = classifier.get_quasi_ids()
    direct_ids = ["subject_id"]

    # Resolve anonymisation params (prevalence-relative t-closeness)
    exp_config = {"k": 15, "l": 2, "t": 0.15, "epsilon": 5.0}
    resolved = resolve_params(exp_config, assembled.prevalence, prevalence_relative=True)

    df_anon, _stats = apply_anonymisation(
        df_processed, anon_level, quasi_ids, direct_ids, target,
        params=resolved, max_suppression=0.40,
    )

    # 5. Extract features (same logic as pipeline.py)
    source_label_cols = assembled.source_label_columns
    X = classifier.get_features_for_training(
        df_anon,
        include_quasi_ids=(anon_level != "mimic-without-quasiid"),
        extra_exclude=source_label_cols,
    )
    y = classifier.get_target(df_anon)

    # 6. Train model
    model_params = model_configs[model_type]["params"]
    trainer = ModelTrainer(model_type, model_params, balance_classes=True)
    model, X_train, X_test, y_train, y_test = trainer.train(X, y)
    metrics = trainer.evaluate(X_test, y_test)

    # 7. Serialise
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # Model
    if model_type == "mlp":
        import torch
        torch.save(
            {"net": trainer.model._net, "config": {
                "hidden_dims": trainer.model.hidden_dims,
                "dropout": trainer.model.dropout,
                "lr": trainer.model.lr,
                "epochs": trainer.model.epochs,
                "batch_size": trainer.model.batch_size,
                "random_state": trainer.model.random_state,
            }},
            artifact_dir / "model.pt",
        )
    else:
        joblib.dump(trainer.model, artifact_dir / "model.joblib")

    # Preprocessor — update scaler from trainer if applicable
    if trainer.scaler is not None:
        serving_pp.scaler = trainer.scaler
    serving_pp.save(artifact_dir / "preprocessor.joblib")

    # Metadata
    feature_names = list(X_train.columns)
    metadata = {
        "target": target,
        "model_type": model_type,
        "anonymisation_level": anon_level,
        "environment_name": env_spec.name,
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "training_metrics": {k: round(v, 6) for k, v in metrics.items()},
        "training_rows": len(X_train),
        "training_timestamp": datetime.now().isoformat(),
        "artifact_version": "1.0.0",
        "target_prevalence": round(assembled.prevalence, 6),
        "quasi_identifiers": assembled.quasi_ids,
        "source_tables": env_spec.source_tables,
    }
    with open(artifact_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    duration = time.time() - t0
    logger.info(
        f"EXPORTED {key} — AUC={metrics['auc_roc']:.4f}  "
        f"features={len(feature_names)}  rows={len(X_train)}  "
        f"time={duration:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model artifacts for serving")
    parser.add_argument(
        "--targets", nargs="+", default=None,
        help=f"Targets to export (default: all). Available: {ALL_TARGETS}",
    )
    parser.add_argument(
        "--levels", nargs="+", default=None,
        help=f"Anonymisation levels (default: all). Available: {ALL_LEVELS}",
    )
    parser.add_argument(
        "--models", nargs="+", default=None,
        help=(
            f"Model types (default: {DEFAULT_MODELS}). "
            "Available: xgboost, logistic_regression, random_forest, mlp"
        ),
    )
    parser.add_argument(
        "--output-dir", type=str, default=str(ARTIFACTS_DIR),
        help="Output directory for artifacts",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="Quick smoke test: 1 target (readmission_30d), 1 level (none), 1 model (xgboost)",
    )
    args = parser.parse_args()

    targets = args.targets or ALL_TARGETS
    levels = args.levels or ALL_LEVELS
    models = args.models or DEFAULT_MODELS
    output_dir = Path(args.output_dir)

    if args.smoke:
        targets = ["readmission_30d"]
        levels = ["none"]
        models = ["xgboost"]

    model_configs = load_model_configs()

    total = len(targets) * len(levels) * len(models)
    logger.info(
        f"Exporting {total} artifacts: {len(targets)} targets x "
        f"{len(levels)} levels x {len(models)} models"
    )
    logger.info(f"Output directory: {output_dir}")

    done = 0
    for target in targets:
        if target not in SPECS:
            logger.warning(f"Unknown target '{target}', skipping")
            continue
        for model_type in models:
            if model_type not in model_configs:
                logger.warning(f"Unknown model '{model_type}', skipping")
                continue
            for level in levels:
                try:
                    export_one(target, model_type, level, model_configs, output_dir)
                    done += 1
                except Exception:
                    logger.error(f"FAILED: {target}__{model_type}__{level}", exc_info=True)

    logger.info(f"Export complete: {done}/{total} artifacts")


if __name__ == "__main__":
    main()
