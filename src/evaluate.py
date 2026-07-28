"""
evaluate.py
-----------
Metrics that answer: does the model add value vs naive baselines?

Includes:
- regression error (IC, RMSE, MAE)
- direction hit-rate / precision / recall
- simple long/flat (or long/short) strategy Sharpe & max drawdown
- buy-and-hold comparison on the same dates
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)


def _to_numpy(x) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


def information_coefficient(y_true, y_pred) -> float:
    """Pearson IC between predictions and realized forward returns."""
    yt, yp = _to_numpy(y_true), _to_numpy(y_pred)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if mask.sum() < 3:
        return float("nan")
    if np.std(yt[mask]) < 1e-12 or np.std(yp[mask]) < 1e-12:
        return 0.0
    return float(np.corrcoef(yt[mask], yp[mask])[0, 1])


def hit_rate(y_true_direction, y_pred_scores, threshold: float = 0.0) -> float:
    """Fraction of times predicted direction matches realized direction."""
    yt = _to_numpy(y_true_direction)
    yp = _to_numpy(y_pred_scores)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if mask.sum() == 0:
        return float("nan")
    pred_dir = (yp[mask] > threshold).astype(float)
    return float(np.mean(pred_dir == yt[mask]))


def max_drawdown(equity_curve: pd.Series) -> float:
    """Maximum peak-to-trough decline (negative number)."""
    if equity_curve.empty:
        return float("nan")
    cummax = equity_curve.cummax()
    dd = equity_curve / cummax - 1.0
    return float(dd.min())


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate_annual: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    r = returns.dropna()
    if len(r) < 2 or r.std() < 1e-12:
        return float("nan")
    excess = r - risk_free_rate_annual / periods_per_year
    return float(np.sqrt(periods_per_year) * excess.mean() / excess.std())


def strategy_returns_from_scores(
    forward_returns: pd.Series,
    scores: pd.Series,
    mode: str = "long_flat",
    threshold: float = 0.0,
) -> pd.Series:
    """
    Convert prediction scores into a simple position and strategy return.

    Modes
    -----
    long_flat : +1 if score > threshold else 0  (no shorting)
    long_short: +1 if score > threshold else -1

    IMPORTANT: uses forward_returns aligned to the prediction date t
    (return from t → t+h). No cost model here — gross of transaction costs.
    """
    fr = forward_returns.astype(float)
    sc = scores.astype(float)
    if mode == "long_flat":
        pos = (sc > threshold).astype(float)
    elif mode == "long_short":
        pos = np.where(sc > threshold, 1.0, -1.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return pd.Series(pos, index=fr.index, dtype=float) * fr


def buy_and_hold_returns(forward_returns: pd.Series) -> pd.Series:
    return forward_returns.astype(float)


def evaluate_predictions(
    df: pd.DataFrame,
    task: str = "regression",
    risk_free_rate_annual: float = 0.0,
    trading_days_per_year: int = 252,
    score_threshold: float = 0.0,
) -> dict:
    """
    Evaluate a walk-forward prediction frame.

    Expected columns: date, y_true, y_pred, and optionally y_true_direction.
    For regression, y_true should be the forward return.
    """
    if df.empty:
        return {"error": "empty predictions"}

    work = df.copy()
    work = work.sort_values("date")
    y_true = work["y_true"].astype(float)
    y_pred = work["y_pred"].astype(float)

    metrics: dict = {
        "n_obs": int(len(work)),
        "n_folds": int(work["fold_id"].nunique()) if "fold_id" in work.columns else None,
    }

    if task == "regression":
        metrics["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
        metrics["ic_pearson"] = information_coefficient(y_true, y_pred)
        # Direction from sign of return / prediction
        true_dir = (y_true > 0).astype(float)
        if "y_true_direction" in work.columns and work["y_true_direction"].notna().any():
            true_dir = work["y_true_direction"].astype(float)
        metrics["hit_rate"] = hit_rate(true_dir, y_pred, threshold=score_threshold)
        fwd = y_true
    else:
        # Classification: y_true is 0/1; y_pred may be probability or label
        true_dir = y_true
        pred_label = (y_pred > 0.5).astype(int) if y_pred.min() >= 0 and y_pred.max() <= 1 else (y_pred > score_threshold).astype(int)
        metrics["accuracy"] = float(accuracy_score(true_dir, pred_label))
        metrics["precision"] = float(precision_score(true_dir, pred_label, zero_division=0))
        metrics["recall"] = float(recall_score(true_dir, pred_label, zero_division=0))
        metrics["hit_rate"] = metrics["accuracy"]
        # Need actual forward returns for strategy metrics — expect column if present
        if "y_return" in work.columns:
            fwd = work["y_return"].astype(float)
        else:
            fwd = None

    # Strategy vs buy-and-hold (only when we have forward returns)
    if task == "regression" or fwd is not None:
        assert fwd is not None
        strat = strategy_returns_from_scores(fwd, y_pred, mode="long_flat", threshold=score_threshold)
        bah = buy_and_hold_returns(fwd)
        equity_strat = (1 + strat.fillna(0)).cumprod()
        equity_bah = (1 + bah.fillna(0)).cumprod()

        metrics["strategy_sharpe"] = sharpe_ratio(strat, risk_free_rate_annual, trading_days_per_year)
        metrics["strategy_max_drawdown"] = max_drawdown(equity_strat)
        metrics["strategy_total_return"] = float(equity_strat.iloc[-1] - 1) if len(equity_strat) else float("nan")
        metrics["buyhold_sharpe"] = sharpe_ratio(bah, risk_free_rate_annual, trading_days_per_year)
        metrics["buyhold_max_drawdown"] = max_drawdown(equity_bah)
        metrics["buyhold_total_return"] = float(equity_bah.iloc[-1] - 1) if len(equity_bah) else float("nan")
        metrics["excess_sharpe_vs_buyhold"] = (
            metrics["strategy_sharpe"] - metrics["buyhold_sharpe"]
            if np.isfinite(metrics["strategy_sharpe"]) and np.isfinite(metrics["buyhold_sharpe"])
            else float("nan")
        )

    return metrics


def compare_to_naive(
    model_metrics: dict,
    naive_metrics: dict,
    keys: Optional[list[str]] = None,
) -> dict:
    """Difference model - naive for selected metrics (positive = model better for IC/Sharpe/hit_rate)."""
    keys = keys or [
        "ic_pearson",
        "hit_rate",
        "strategy_sharpe",
        "rmse",
        "accuracy",
    ]
    out = {}
    for k in keys:
        if k in model_metrics and k in naive_metrics:
            mv, nv = model_metrics[k], naive_metrics[k]
            if mv is None or nv is None:
                continue
            if not (np.isfinite(mv) and np.isfinite(nv)):
                continue
            # For RMSE, lower is better → report naive - model as "improvement"
            if k in {"rmse", "mae", "strategy_max_drawdown"}:
                out[f"delta_{k}_improvement"] = float(nv - mv)
            else:
                out[f"delta_{k}"] = float(mv - nv)
    return out
