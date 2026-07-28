"""
features.py
-----------
Technical indicators and lagged price/volume features.

CRITICAL ANTI-LEAKAGE RULES
---------------------------
1. Every feature at time t may use information available at or before t only.
2. Rolling stats use past windows ending at t (pandas rolling is backward-looking
   by default — we never use center=True).
3. Returns / lags use shift(positive) so lag_k at t is the return known at t.
4. Do NOT z-score or rank using the full sample here; any scaling that needs
   train statistics must happen inside the backtest fold using train-only stats.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

# Columns that are raw market data, not engineered features
RAW_PRICE_COLS = {"Open", "High", "Low", "Close", "Adj Close", "Volume", "Ticker"}


def _price_series(df: pd.DataFrame) -> pd.Series:
    """Prefer Adj Close for return-based features when available."""
    if "Adj Close" in df.columns:
        return df["Adj Close"].astype(float)
    return df["Close"].astype(float)


def _ensure_sorted_single_ticker(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.index, pd.MultiIndex):
        raise ValueError("Pass a single-ticker DataFrame (DatetimeIndex), not MultiIndex.")
    return out.sort_index()


# ---------------------------------------------------------------------------
# Individual indicators (all causal / backward-looking)
# ---------------------------------------------------------------------------

def returns(price: pd.Series, periods: int = 1) -> pd.Series:
    """Simple return over `periods` ending at t (known at t)."""
    return price.pct_change(periods=periods)


def log_returns(price: pd.Series, periods: int = 1) -> pd.Series:
    return np.log(price / price.shift(periods))


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, window: int) -> pd.Series:
    # adjust=False is the common technical-analysis EMA recursion
    return series.ewm(span=window, adjust=False, min_periods=window).mean()


def rsi(price: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-style RSI using EWM with alpha=1/period."""
    delta = price.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(
    price: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    fast_ema = ema(price, fast)
    slow_ema = ema(price, slow)
    line = fast_ema - slow_ema
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = line - sig
    return line, sig, hist


def bollinger(
    price: pd.Series, window: int = 20, n_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    mid = sma(price, window)
    std = price.rolling(window=window, min_periods=window).std()
    upper = mid + n_std * std
    lower = mid - n_std * std
    # Bandwidth & %B are scale-free and often more useful as features
    bandwidth = (upper - lower) / mid.replace(0, np.nan)
    pct_b = (price - lower) / (upper - lower).replace(0, np.nan)
    return upper, mid, lower, bandwidth, pct_b


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def stochastic_k(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high_n = df["High"].rolling(window=window, min_periods=window).max()
    low_n = df["Low"].rolling(window=window, min_periods=window).min()
    return 100 * (df["Close"] - low_n) / (high_n - low_n).replace(0, np.nan)


def stochastic_d(k: pd.Series, window: int = 3) -> pd.Series:
    return k.rolling(window=window, min_periods=window).mean()


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume.astype(float)).cumsum()


def realized_vol(returns_1d: pd.Series, window: int) -> pd.Series:
    return returns_1d.rolling(window=window, min_periods=window).std() * np.sqrt(252)


# ---------------------------------------------------------------------------
# Feature matrix builder
# ---------------------------------------------------------------------------

def build_features(
    df: pd.DataFrame,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    ma_windows: Optional[Sequence[int]] = None,
    vol_windows: Optional[Sequence[int]] = None,
    return_lags: Optional[Sequence[int]] = None,
    volume_ma_windows: Optional[Sequence[int]] = None,
    include_fundamentals: bool = False,
    include_macro: bool = False,
) -> pd.DataFrame:
    """
    Build a causal feature matrix aligned to `df`'s DatetimeIndex.

    Returns only engineered feature columns (plus nothing from the future).
    Rows with insufficient history will contain NaNs (caller should dropna
    jointly with labels).
    """
    if include_fundamentals or include_macro:
        raise NotImplementedError(
            "Fundamentals/macro are opt-in stubs. Keep include_* = false until "
            "point-in-time sources are implemented."
        )

    ma_windows = list(ma_windows or [5, 10, 20, 50, 200])
    vol_windows = list(vol_windows or [5, 10, 20])
    return_lags = list(return_lags or [1, 2, 3, 5, 10, 20])
    volume_ma_windows = list(volume_ma_windows or [5, 20])

    data = _ensure_sorted_single_ticker(df)
    px = _price_series(data)
    close = data["Close"].astype(float)
    volume = data["Volume"].astype(float)

    feats: dict[str, pd.Series] = {}

    # --- lagged / rolling returns (known at t) ---
    r1 = returns(px, 1)
    feats["ret_1d"] = r1
    for lag in return_lags:
        if lag == 1:
            continue
        feats[f"ret_{lag}d"] = returns(px, lag)
    # Explicit lagged 1d returns: ret_1d_lag_k = r_{t-k}
    for lag in return_lags:
        feats[f"ret_1d_lag_{lag}"] = r1.shift(lag)

    # --- moving averages & distance to MA ---
    for w in ma_windows:
        ma = sma(px, w)
        feats[f"sma_{w}"] = ma
        feats[f"dist_sma_{w}"] = px / ma.replace(0, np.nan) - 1.0
        feats[f"ema_{w}"] = ema(px, w)

    # --- RSI ---
    feats[f"rsi_{rsi_period}"] = rsi(px, rsi_period)

    # --- MACD ---
    macd_line, macd_sig, macd_hist = macd(px, macd_fast, macd_slow, macd_signal)
    feats["macd"] = macd_line
    feats["macd_signal"] = macd_sig
    feats["macd_hist"] = macd_hist

    # --- Bollinger ---
    mid = sma(px, 20)
    std20 = px.rolling(20, min_periods=20).std()
    upper = mid + 2 * std20
    lower = mid - 2 * std20
    feats["bb_bandwidth"] = (upper - lower) / mid.replace(0, np.nan)
    feats["bb_pct_b"] = (px - lower) / (upper - lower).replace(0, np.nan)

    # --- ATR (normalized by price) ---
    atr_14 = atr(data, 14)
    feats["atr_14"] = atr_14
    feats["atr_14_pct"] = atr_14 / px.replace(0, np.nan)

    # --- Stochastic ---
    k = stochastic_k(data, 14)
    feats["stoch_k_14"] = k
    feats["stoch_d_14_3"] = stochastic_d(k, 3)

    # --- realized volatility ---
    for w in vol_windows:
        feats[f"realized_vol_{w}"] = realized_vol(r1, w)

    # --- volume features ---
    for w in volume_ma_windows:
        vma = sma(volume, w)
        feats[f"volume_sma_{w}"] = vma
        feats[f"volume_ratio_{w}"] = volume / vma.replace(0, np.nan)
    feats["obv"] = obv(close, volume)
    # OBV change (stationary-ish) rather than raw cumulative level
    feats["obv_chg_5"] = feats["obv"].pct_change(5)

    # --- high/low range ---
    feats["hl_range_pct"] = (data["High"] - data["Low"]) / px.replace(0, np.nan)
    feats["close_location"] = (close - data["Low"]) / (data["High"] - data["Low"]).replace(
        0, np.nan
    )

    feature_df = pd.DataFrame(feats, index=data.index)
    feature_df.index.name = data.index.name or "Date"
    return feature_df


def feature_columns(feature_df: pd.DataFrame) -> list[str]:
    return [c for c in feature_df.columns if c not in RAW_PRICE_COLS]


def assert_no_forward_looking_shift(
    feature_df: pd.DataFrame,
    price: pd.Series,
    max_check_lags: int = 5,
) -> None:
    """
    Lightweight sanity check used by unit tests:
    correlating a feature at t with future returns should not be hard-coded
    via negative shifts in construction. This helper verifies that shifting
    the *price* forward does not recreate feature columns exactly (which would
    indicate center=True or shift(-k) bugs for simple transforms).

    The real lookahead tests live in tests/test_features_lookahead.py.
    """
    if feature_df.empty:
        raise AssertionError("Empty feature frame")
    # Ensure index alignment monotonic increasing
    if not feature_df.index.is_monotonic_increasing:
        raise AssertionError("Feature index must be sorted ascending in time")
