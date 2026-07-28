"""Smoke tests for label construction (forward-looking by design, on y only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.labels import align_features_and_labels, build_labels, forward_return


def test_forward_return_uses_future_price():
    px = pd.Series([100.0, 110.0, 121.0], index=pd.bdate_range("2020-01-01", periods=3))
    fr = forward_return(px, horizon=1)
    assert fr.iloc[0] == pytest.approx(0.10)
    assert fr.iloc[1] == pytest.approx(0.10)
    assert np.isnan(fr.iloc[2])


def test_build_labels_classification():
    df = pd.DataFrame(
        {"Adj Close": [100.0, 101.0, 99.0, 102.0]},
        index=pd.bdate_range("2020-01-01", periods=4),
    )
    labels = build_labels(df, horizon=1, task="classification")
    assert labels["y"].iloc[0] == 1.0  # up
    assert labels["y"].iloc[1] == 0.0  # down
    assert np.isnan(labels["y"].iloc[-1])


def test_align_drops_warmup_and_tail():
    idx = pd.bdate_range("2020-01-01", periods=10)
    features = pd.DataFrame({"a": [np.nan, np.nan, 1, 2, 3, 4, 5, 6, 7, 8]}, index=idx)
    labels = pd.DataFrame(
        {
            "y": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, np.nan],
            "y_return": [0.1] * 9 + [np.nan],
            "y_direction": [1.0] * 9 + [np.nan],
        },
        index=idx,
    )
    X, y = align_features_and_labels(features, labels)
    assert X.index.min() == idx[2]
    assert X.index.max() == idx[8]
    assert len(X) == 7
