"""
In-process model registry.

Discovers model artifacts on disk, lazily loads them on first request,
and caches them in memory.  Replaces MLflow in Phase 0; the interface is
designed so an MLflow-backed implementation can drop in later (Phase 1+).

Artifact layout on disk::

    artifacts/
      {target}__{model_type}__{anon_level}/
        model.joblib          # or model.pt for MLP
        preprocessor.joblib
        metadata.json
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

from src.serving.preprocessing import ServingPreprocessor

logger = logging.getLogger(__name__)

ARTIFACT_SEP = "__"  # target__model_type__anon_level


@dataclass
class ArtifactMetadata:
    """Parsed metadata.json for one artifact."""

    target: str
    model_type: str
    anonymisation_level: str
    environment_name: str = ""
    feature_names: List[str] = field(default_factory=list)
    feature_count: int = 0
    training_metrics: Dict[str, float] = field(default_factory=dict)
    training_rows: int = 0
    artifact_version: str = "1.0.0"

    @classmethod
    def from_json(cls, path: Path) -> "ArtifactMetadata":
        with open(path) as f:
            data = json.load(f)
        return cls(
            target=data["target"],
            model_type=data["model_type"],
            anonymisation_level=data["anonymisation_level"],
            environment_name=data.get("environment_name", ""),
            feature_names=data.get("feature_names", []),
            feature_count=data.get("feature_count", 0),
            training_metrics=data.get("training_metrics", {}),
            training_rows=data.get("training_rows", 0),
            artifact_version=data.get("artifact_version", "1.0.0"),
        )


@dataclass
class LoadedModel:
    """A fully loaded, ready-to-serve model artifact."""

    model: Any
    preprocessor: ServingPreprocessor
    metadata: ArtifactMetadata


class ModelRegistry:
    """Discovers and lazily loads model artifacts from an artifacts directory."""

    def __init__(self, artifacts_dir: str | Path) -> None:
        self._artifacts_dir = Path(artifacts_dir)
        self._manifest: Dict[str, ArtifactMetadata] = {}
        self._cache: Dict[str, LoadedModel] = {}
        self._scan()

    # ----- public API --------------------------------------------------------

    def get(self, target: str, model_type: str, anon_level: str) -> LoadedModel:
        """Return a loaded model, lazily deserialising on first access."""
        key = self._key(target, model_type, anon_level)
        if key not in self._manifest:
            raise KeyError(
                f"No artifact for target='{target}', model_type='{model_type}', "
                f"anonymisation_level='{anon_level}'"
            )
        if key not in self._cache:
            self._cache[key] = self._load(key)
        return self._cache[key]

    def has(self, target: str, model_type: str, anon_level: str) -> bool:
        return self._key(target, model_type, anon_level) in self._manifest

    def list_available(self) -> List[ArtifactMetadata]:
        return list(self._manifest.values())

    @property
    def count(self) -> int:
        return len(self._manifest)

    # ----- internals ---------------------------------------------------------

    @staticmethod
    def _key(target: str, model_type: str, anon_level: str) -> str:
        return f"{target}{ARTIFACT_SEP}{model_type}{ARTIFACT_SEP}{anon_level}"

    def _scan(self) -> None:
        """Walk artifacts_dir and index every metadata.json found."""
        if not self._artifacts_dir.exists():
            logger.warning(f"Artifacts directory not found: {self._artifacts_dir}")
            return
        for meta_path in self._artifacts_dir.rglob("metadata.json"):
            try:
                meta = ArtifactMetadata.from_json(meta_path)
                key = self._key(meta.target, meta.model_type, meta.anonymisation_level)
                self._manifest[key] = meta
            except Exception:
                logger.warning(f"Skipping malformed artifact: {meta_path}", exc_info=True)
        logger.info(f"Model registry scanned: {len(self._manifest)} artifacts found")

    def _load(self, key: str) -> LoadedModel:
        """Deserialise model + preprocessor from disk."""
        meta = self._manifest[key]
        artifact_dir = self._artifacts_dir / key

        # Load model
        model_path = artifact_dir / "model.joblib"
        pt_path = artifact_dir / "model.pt"

        if model_path.exists():
            model = joblib.load(model_path)
        elif pt_path.exists():
            import torch
            from src.models.trainer import _MLPClassifierWrapper

            checkpoint = torch.load(pt_path, map_location="cpu", weights_only=False)
            wrapper = _MLPClassifierWrapper(**checkpoint["config"])
            wrapper._net = checkpoint["net"]
            wrapper._net.eval()
            model = wrapper
        else:
            raise FileNotFoundError(f"No model file in {artifact_dir}")

        # Load preprocessor
        preprocessor = ServingPreprocessor.load(artifact_dir / "preprocessor.joblib")

        logger.info(f"Loaded artifact: {key}")
        return LoadedModel(model=model, preprocessor=preprocessor, metadata=meta)
