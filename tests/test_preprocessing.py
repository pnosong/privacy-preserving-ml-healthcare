"""Unit tests for ServingPreprocessor."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.serving.preprocessing import ServingPreprocessor


@pytest.fixture()
def sample_df():
    rng = np.random.RandomState(0)
    return pd.DataFrame({
        "feat_a": rng.randn(100),
        "feat_b": rng.randn(100),
        "cat_col": rng.choice(["A", "B", "C"], 100),
        "target": rng.randint(0, 2, 100),
    })


def test_fit_transform_roundtrip(sample_df):
    sp = ServingPreprocessor()
    sp.fit(sample_df, target_col="target")
    out = sp.transform(sample_df)
    assert out.shape[1] == 3  # feat_a, feat_b, cat_col (target excluded)
    assert not out.isnull().any().any()


def test_save_load(sample_df, tmp_path):
    sp = ServingPreprocessor()
    sp.fit(sample_df, target_col="target")

    path = tmp_path / "pp.joblib"
    sp.save(path)
    loaded = ServingPreprocessor.load(path)

    original = sp.transform(sample_df)
    restored = loaded.transform(sample_df)
    pd.testing.assert_frame_equal(original, restored)


def test_missing_values_imputed(sample_df):
    sp = ServingPreprocessor()
    sp.fit(sample_df, target_col="target")

    # Introduce NaN
    df_with_nan = sample_df.copy()
    df_with_nan.loc[0, "feat_a"] = np.nan
    out = sp.transform(df_with_nan)
    assert not out["feat_a"].isnull().any()


def test_unseen_category_handled(sample_df):
    sp = ServingPreprocessor()
    sp.fit(sample_df, target_col="target")

    new_row = pd.DataFrame([{"feat_a": 1.0, "feat_b": 2.0, "cat_col": "NEVER_SEEN"}])
    out = sp.transform(new_row)
    assert out.shape[0] == 1
    assert not out.isnull().any().any()


def test_scaling(sample_df):
    sp = ServingPreprocessor()
    sp.fit(sample_df, target_col="target", needs_scaling=True)
    out = sp.transform(sample_df)
    # Scaled numerics should have mean ~ 0
    assert abs(out["feat_a"].mean()) < 0.5
