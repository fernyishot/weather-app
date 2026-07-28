"""
labels.py
---------
Define prediction targets without leaking future information into features.

Labels at time t use prices from t+1 ... t+horizon. Features at t must NOT
use those future prices. When labels overlap across rows (horizon > 1),
consider purge/embargo in the walk-forward splitter.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd

TaskType = Literal["regression", "classification"]


def _price_series(df: pd.DataFrame) -> pd.Series:
    if "Adj Close" in df.columns:
        return df["Adj Close"].astype(float)
    return df["Close"].astype(float)


def forward_return(price: pd.Series, horizon: int = 1) -> pd.Series:
    """
    Simple forward return: (P_{t+h} / P_t) - 1.

    This value is UNKNOWN at time t — it is the regression target.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return price.shift(-horizon) / price - 1.0


def forward_log_return(price: pd.Series, horizon: int = 1) -> pd.Series:
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return np.log(price.shift(-horizon) / price)


def direction_label(
    fwd_ret: pd.Series,
    threshold: float = 0.0,
) -> pd.Series:
    """
    Binary direction: 1 if forward return > threshold, else 0.

    Rows where fwd_ret is NaN stay NaN (end of series).
    """
    out = pd.Series(np.nan, index=fwd_ret.index, dtype=float)
    valid = fwd_ret.notna()
    out.loc[valid] = (fwd_ret.loc[valid] > threshold).astype(float)
    return out


def build_labels(
    df: pd.DataFrame,
    horizon: int = 1,
    task: TaskType = "regression",
    direction_threshold: float = 0.0,
    use_log_return: bool = False,
) -> pd.DataFrame:
    """
    Build a label DataFrame aligned to df's index.

    Columns
    -------
    y_return : float
        Forward simple (or log) return over `horizon` days.
    y_direction : float in {0, 1}
        Always computed for evaluation (hit-rate), even in regression mode.
    y : float
        The training target — y_return or y_direction depending on `task`.
    """
    if isinstance(df.index, pd.MultiIndex):
        raise ValueError("Pass a single-ticker DataFrame with DatetimeIndex.")

    data = df.sort_index()
    price = _price_series(data)

    y_ret = forward_log_return(price, horizon) if use_log_return else forward_return(price, horizon)
    y_dir = direction_label(y_ret if not use_log_return else forward_return(price, horizon), direction_threshold)

    labels = pd.DataFrame(
        {
            "y_return": y_ret,
            "y_direction": y_dir,
        },
        index=data.index,
    )
    if task == "regression":
        labels["y"] = labels["y_return"]
    elif task == "classification":
        labels["y"] = labels["y_direction"]
    else:
        raise ValueError(f"Unknown task: {task}")

    labels.attrs["horizon"] = horizon
    labels.attrs["task"] = task
    return labels


def align_features_and_labels(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    feature_cols: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Inner-join on index and drop rows with NaN features or NaN target.

    This removes warmup rows (indicator windows) and the final `horizon` rows
    (unknown forward returns) — correct and necessary.
    """
    cols = feature_cols or list(features.columns)
    merged = features[cols].join(labels, how="inner")
    merged = merged.dropna(subset=cols + ["y"])
    X = merged[cols]
    y_df = merged[labels.columns]
    return X, y_df
