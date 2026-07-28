"""
Unit tests that catch lookahead bias in feature engineering.

Strategy:
1. Build features on a full synthetic series.
2. Truncate the series (remove future rows) and rebuild features.
3. Assert that features on overlapping historical dates are identical —
   if a feature used future data, truncating the future would change the past.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import build_features, rsi, sma, returns, macd


def _make_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n)
    # Geometric random walk
    rets = rng.normal(0.0003, 0.01, size=n)
    close = 100 * np.exp(np.cumsum(rets))
    open_ = close * (1 + rng.normal(0, 0.001, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, n))
    volume = rng.integers(1_000_000, 5_000_000, size=n)
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close,
            "Volume": volume,
        },
        index=dates,
    )


def test_features_invariant_to_future_truncation():
    """Past features must not change when future rows are removed."""
    full = _make_ohlcv(400)
    cutoff = full.index[300]
    truncated = full.loc[:cutoff]

    feat_full = build_features(full)
    feat_trunc = build_features(truncated)

    # Compare on the truncated index (excluding rows that may still be NaN warmup)
    common = feat_trunc.dropna().index.intersection(feat_full.dropna().index)
    assert len(common) > 50

    a = feat_full.loc[common]
    b = feat_trunc.loc[common]
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-10, atol=1e-10)


def test_no_center_true_in_rolling_helpers():
    """SMA at t must equal mean of [t-window+1, t], not a centered window."""
    s = pd.Series(np.arange(1, 21, dtype=float))
    window = 5
    got = sma(s, window)
    # At index 4 (0-based), SMA should be mean(1..5)=3
    assert got.iloc[4] == pytest.approx(3.0)
    # Centered would differ at edges; ensure last point uses last 5 values only
    assert got.iloc[-1] == pytest.approx(np.mean(np.arange(16, 21, dtype=float)))


def test_returns_are_backward_looking():
    px = pd.Series([100.0, 110.0, 105.0, 120.0])
    r = returns(px, 1)
    assert np.isnan(r.iloc[0])
    assert r.iloc[1] == pytest.approx(0.10)
    assert r.iloc[2] == pytest.approx(105 / 110 - 1)
    assert r.iloc[3] == pytest.approx(120 / 105 - 1)


def test_rsi_stable_under_future_extension():
    full = _make_ohlcv(200)
    px = full["Adj Close"]
    rsi_full = rsi(px, 14)
    rsi_trunc = rsi(px.iloc[:150], 14)
    common = rsi_trunc.dropna().index
    np.testing.assert_allclose(
        rsi_full.loc[common].to_numpy(),
        rsi_trunc.loc[common].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_macd_stable_under_future_extension():
    full = _make_ohlcv(250)
    px = full["Adj Close"]
    line_f, sig_f, hist_f = macd(px)
    line_t, sig_t, hist_t = macd(px.iloc[:180])
    common = line_t.dropna().index.intersection(sig_t.dropna().index)
    np.testing.assert_allclose(line_f.loc[common], line_t.loc[common], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(sig_f.loc[common], sig_t.loc[common], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(hist_f.loc[common], hist_t.loc[common], rtol=1e-10, atol=1e-10)


def test_feature_matrix_has_expected_indicators():
    df = _make_ohlcv(260)
    feats = build_features(df)
    expected_substrings = [
        "ret_1d",
        "rsi_14",
        "macd",
        "sma_20",
        "sma_200",
        "realized_vol_20",
        "volume_ratio_20",
        "atr_14",
        "bb_pct_b",
        "stoch_k_14",
        "obv",
    ]
    cols = set(feats.columns)
    for name in expected_substrings:
        assert any(name in c for c in cols), f"Missing feature like {name}"


def test_fundamentals_flag_raises():
    df = _make_ohlcv(100)
    with pytest.raises(NotImplementedError):
        build_features(df, include_fundamentals=True)
