"""Tests for the ModelRegistry."""

import pytest

from src.serving.model_registry import ModelRegistry


def test_registry_scan(artifacts_dir):
    registry = ModelRegistry(artifacts_dir)
    assert registry.count == 1


def test_registry_get(artifacts_dir):
    registry = ModelRegistry(artifacts_dir)
    loaded = registry.get("readmission_30d", "xgboost", "none")
    assert loaded.model is not None
    assert loaded.preprocessor is not None
    assert loaded.metadata.target == "readmission_30d"


def test_registry_has(artifacts_dir):
    registry = ModelRegistry(artifacts_dir)
    assert registry.has("readmission_30d", "xgboost", "none")
    assert not registry.has("nonexistent", "xgboost", "none")


def test_registry_missing_raises(artifacts_dir):
    registry = ModelRegistry(artifacts_dir)
    with pytest.raises(KeyError):
        registry.get("nonexistent", "xgboost", "none")


def test_registry_list_available(artifacts_dir):
    registry = ModelRegistry(artifacts_dir)
    items = registry.list_available()
    assert len(items) == 1
    assert items[0].target == "readmission_30d"


def test_registry_empty_dir(tmp_path):
    registry = ModelRegistry(tmp_path)
    assert registry.count == 0
