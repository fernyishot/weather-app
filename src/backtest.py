"""
backtest.py
-----------
Walk-forward / expanding-window validation for time series.

NEVER shuffle. NEVER use random k-fold on temporal financial data.

Fold structure (expanding)::

    |-------- train --------| purge | embargo |-- test --|
                                         time →

- train ends strictly before test
- optional purge gap when labels overlap (horizon > 1)
- optional embargo after purge before test begins
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Literal, Optional, Sequence

import numpy as np
import pandas as pd

Scheme = Literal["expanding", "rolling"]


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_idx: np.ndarray  # positional indices into the aligned frame
    test_idx: np.ndarray


@dataclass
class WalkForwardConfig:
    scheme: Scheme = "expanding"
    train_min_periods: int = 504
    test_periods: int = 63
    purge_periods: int = 0
    embargo_periods: int = 0
    step: Optional[int] = None  # defaults to test_periods
    rolling_train_periods: Optional[int] = None  # required if scheme=rolling

    def resolved_step(self) -> int:
        return self.step if self.step is not None else self.test_periods


def iter_walk_forward_splits(
    index: Sequence[pd.Timestamp] | pd.DatetimeIndex | pd.Index,
    config: WalkForwardConfig,
) -> Iterator[WalkForwardFold]:
    """
    Yield walk-forward folds over a sorted DatetimeIndex-like sequence.

    The `index` must be strictly increasing in time (no shuffle).
    """
    idx = pd.DatetimeIndex(pd.to_datetime(list(index)))
    if not idx.is_monotonic_increasing:
        raise ValueError("Index must be sorted ascending in time for walk-forward splits.")
    if idx.has_duplicates:
        raise ValueError("Index must not contain duplicate timestamps.")

    n = len(idx)
    step = config.resolved_step()
    if config.train_min_periods < 1:
        raise ValueError("train_min_periods must be >= 1")
    if config.test_periods < 1:
        raise ValueError("test_periods must be >= 1")
    if step < 1:
        raise ValueError("step must be >= 1")

    gap = config.purge_periods + config.embargo_periods
    fold_id = 0
    train_end_pos = config.train_min_periods - 1

    while True:
        test_start_pos = train_end_pos + 1 + gap
        test_end_pos = test_start_pos + config.test_periods - 1
        if test_start_pos >= n or test_end_pos >= n:
            # Allow a final shorter test fold if at least 1 test point remains
            if test_start_pos < n:
                test_end_pos = n - 1
            else:
                break

        if config.scheme == "expanding":
            train_start_pos = 0
        elif config.scheme == "rolling":
            win = config.rolling_train_periods or config.train_min_periods
            train_start_pos = max(0, train_end_pos - win + 1)
        else:
            raise ValueError(f"Unknown scheme: {config.scheme}")

        train_idx = np.arange(train_start_pos, train_end_pos + 1)
        test_idx = np.arange(test_start_pos, test_end_pos + 1)

        # Hard invariants against leakage
        if train_idx.size == 0 or test_idx.size == 0:
            break
        if train_idx.max() >= test_idx.min():
            raise AssertionError(
                f"Leakage: train max pos {train_idx.max()} >= test min pos {test_idx.min()}"
            )
        if gap > 0 and test_idx.min() - train_idx.max() - 1 < gap:
            raise AssertionError("Purge/embargo gap not respected")

        yield WalkForwardFold(
            fold_id=fold_id,
            train_start=idx[train_idx[0]],
            train_end=idx[train_idx[-1]],
            test_start=idx[test_idx[0]],
            test_end=idx[test_idx[-1]],
            train_idx=train_idx,
            test_idx=test_idx,
        )
        fold_id += 1

        # Advance the train endpoint by `step` (expanding grows; rolling slides)
        train_end_pos = train_end_pos + step
        if train_end_pos >= n - 1:
            break


def splits_to_frame(folds: Sequence[WalkForwardFold]) -> pd.DataFrame:
    rows = []
    for f in folds:
        rows.append(
            {
                "fold_id": f.fold_id,
                "train_start": f.train_start,
                "train_end": f.train_end,
                "test_start": f.test_start,
                "test_end": f.test_end,
                "n_train": len(f.train_idx),
                "n_test": len(f.test_idx),
            }
        )
    return pd.DataFrame(rows)


@dataclass
class FoldPrediction:
    fold_id: int
    dates: pd.DatetimeIndex
    y_true: np.ndarray
    y_pred: np.ndarray
    y_true_direction: Optional[np.ndarray] = None
    ticker: Optional[str] = None


@dataclass
class WalkForwardResult:
    predictions: list[FoldPrediction] = field(default_factory=list)
    folds: list[WalkForwardFold] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        frames = []
        for p in self.predictions:
            df = pd.DataFrame(
                {
                    "date": p.dates,
                    "y_true": p.y_true,
                    "y_pred": p.y_pred,
                    "fold_id": p.fold_id,
                }
            )
            if p.y_true_direction is not None:
                df["y_true_direction"] = p.y_true_direction
            if p.ticker is not None:
                df["ticker"] = p.ticker
            frames.append(df)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)


def run_walk_forward(
    X: pd.DataFrame,
    y: pd.Series,
    model,
    config: WalkForwardConfig,
    y_direction: Optional[pd.Series] = None,
    ticker: Optional[str] = None,
    fit_kwargs: Optional[dict] = None,
) -> WalkForwardResult:
    """
    Fit `model` on each walk-forward train fold and predict the test fold.

    `model` must implement fit(X, y) / predict(X). For classifiers that expose
    predict_proba, predictions use P(class=1) when available.
    """
    fit_kwargs = fit_kwargs or {}
    if not X.index.equals(y.index):
        raise ValueError("X and y must share the same index")
    if not X.index.is_monotonic_increasing:
        raise ValueError("X index must be time-sorted")

    result = WalkForwardResult()
    folds = list(iter_walk_forward_splits(X.index, config))
    result.folds = folds

    for fold in folds:
        X_train = X.iloc[fold.train_idx]
        y_train = y.iloc[fold.train_idx]
        X_test = X.iloc[fold.test_idx]
        y_test = y.iloc[fold.test_idx]

        model.fit(X_train, y_train, **fit_kwargs)

        y_pred: np.ndarray
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X_test)
                if proba.ndim == 2 and proba.shape[1] >= 2:
                    y_pred = proba[:, 1]
                else:
                    y_pred = proba.ravel()
            except (AttributeError, NotImplementedError):
                y_pred = np.asarray(model.predict(X_test)).ravel()
        else:
            y_pred = np.asarray(model.predict(X_test)).ravel()

        y_dir = None
        if y_direction is not None:
            y_dir = y_direction.iloc[fold.test_idx].to_numpy()

        result.predictions.append(
            FoldPrediction(
                fold_id=fold.fold_id,
                dates=pd.DatetimeIndex(X_test.index),
                y_true=y_test.to_numpy(),
                y_pred=y_pred,
                y_true_direction=y_dir,
                ticker=ticker,
            )
        )
    return result
