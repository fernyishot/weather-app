"""
Unit tests for walk-forward splitting invariants (no temporal leakage).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    WalkForwardConfig,
    iter_walk_forward_splits,
    run_walk_forward,
    splits_to_frame,
)
from src.models import RidgeModel, NaivePersistModel


def _idx(n: int = 1000) -> pd.DatetimeIndex:
    return pd.bdate_range("2015-01-01", periods=n)


def test_expanding_train_always_before_test():
    idx = _idx(800)
    cfg = WalkForwardConfig(
        scheme="expanding",
        train_min_periods=200,
        test_periods=50,
        purge_periods=0,
        embargo_periods=0,
        step=50,
    )
    folds = list(iter_walk_forward_splits(idx, cfg))
    assert len(folds) >= 3
    for f in folds:
        assert f.train_end < f.test_start
        assert f.train_idx.max() < f.test_idx.min()
        assert f.train_start <= f.train_end
        assert f.test_start <= f.test_end


def test_purge_and_embargo_gap():
    idx = _idx(600)
    purge, embargo = 5, 3
    cfg = WalkForwardConfig(
        scheme="expanding",
        train_min_periods=100,
        test_periods=20,
        purge_periods=purge,
        embargo_periods=embargo,
        step=20,
    )
    for f in iter_walk_forward_splits(idx, cfg):
        gap = f.test_idx.min() - f.train_idx.max() - 1
        assert gap >= purge + embargo


def test_rejects_unsorted_index():
    idx = _idx(100)
    shuffled = idx.to_series().sample(frac=1.0, random_state=0).index
    cfg = WalkForwardConfig(train_min_periods=30, test_periods=10)
    with pytest.raises(ValueError, match="sorted"):
        list(iter_walk_forward_splits(shuffled, cfg))


def test_rejects_duplicate_timestamps():
    idx = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03"])
    cfg = WalkForwardConfig(train_min_periods=2, test_periods=1)
    with pytest.raises(ValueError, match="duplicate"):
        list(iter_walk_forward_splits(idx, cfg))


def test_rolling_window_caps_train_length():
    idx = _idx(500)
    win = 80
    cfg = WalkForwardConfig(
        scheme="rolling",
        train_min_periods=80,
        rolling_train_periods=win,
        test_periods=20,
        step=20,
    )
    folds = list(iter_walk_forward_splits(idx, cfg))
    assert folds
    # Later folds should have exactly `win` train rows
    for f in folds[1:]:
        assert len(f.train_idx) == win


def test_splits_to_frame_shape():
    idx = _idx(400)
    cfg = WalkForwardConfig(train_min_periods=100, test_periods=25, step=25)
    folds = list(iter_walk_forward_splits(idx, cfg))
    frame = splits_to_frame(folds)
    assert list(frame.columns) == [
        "fold_id",
        "train_start",
        "train_end",
        "test_start",
        "test_end",
        "n_train",
        "n_test",
    ]
    assert len(frame) == len(folds)


class _RecordingModel:
    """Records the max train date seen vs min test date predicted."""

    def __init__(self):
        self.events = []

    def fit(self, X, y, **kwargs):
        self._train_max = X.index.max()
        return self

    def predict(self, X):
        self.events.append((self._train_max, X.index.min(), X.index.max()))
        return np.zeros(len(X))


def test_run_walk_forward_never_trains_on_future():
    idx = _idx(300)
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"ret_1d": rng.normal(0, 0.01, len(idx))}, index=idx)
    y = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    model = _RecordingModel()
    cfg = WalkForwardConfig(train_min_periods=100, test_periods=20, step=20)
    result = run_walk_forward(X, y, model, cfg)
    assert result.predictions
    for train_max, test_min, _test_max in model.events:
        assert train_max < test_min


def test_naive_persist_runs_in_walk_forward():
    idx = _idx(250)
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    X = pd.DataFrame({"ret_1d": r}, index=idx)
    y = r.shift(-1).fillna(0.0)  # pseudo forward return for smoke test
    cfg = WalkForwardConfig(train_min_periods=80, test_periods=20, step=20)
    model = NaivePersistModel(task="regression")
    result = run_walk_forward(X, y, model, cfg)
    assert len(result.to_frame()) > 0


def test_ridge_smoke_walk_forward():
    idx = _idx(250)
    rng = np.random.default_rng(2)
    X = pd.DataFrame(
        {
            "f1": rng.normal(size=len(idx)),
            "f2": rng.normal(size=len(idx)),
        },
        index=idx,
    )
    y = pd.Series(X["f1"] * 0.1 + rng.normal(scale=0.05, size=len(idx)), index=idx)
    cfg = WalkForwardConfig(train_min_periods=80, test_periods=20, step=20)
    result = run_walk_forward(X, y, RidgeModel(alpha=1.0), cfg)
    frame = result.to_frame()
    assert set(["date", "y_true", "y_pred", "fold_id"]).issubset(frame.columns)
