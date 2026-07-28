"""
data_loader.py
--------------
Pull daily OHLCV (and optionally fundamentals) via yfinance.

Design choices for leakage safety:
- Only download historical bars up to `end` (inclusive).
- Cache raw parquet under data/raw/ so runs are reproducible.
- Do NOT adjust features using full-sample statistics here.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OHLCV_COLS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def _normalize_tickers(tickers: Union[str, Sequence[str]]) -> list[str]:
    if isinstance(tickers, str):
        tickers = [t.strip() for t in tickers.split(",") if t.strip()]
    return [t.upper() for t in tickers]


def _cache_path(ticker: str, start: str, end: Optional[str], interval: str) -> Path:
    end_tag = end or "latest"
    safe = f"{ticker}_{start}_{end_tag}_{interval}".replace(":", "-")
    return RAW_DIR / f"{safe}.parquet"


def download_ohlcv(
    tickers: Union[str, Sequence[str]],
    start: str = "2015-01-01",
    end: Optional[str] = None,
    interval: str = "1d",
    cache: bool = True,
    auto_adjust: bool = False,
) -> pd.DataFrame:
    """
    Download daily OHLCV for one or more tickers.

    Returns a MultiIndex DataFrame indexed by (Date, Ticker) with columns:
    Open, High, Low, Close, Adj Close, Volume.

    Parameters
    ----------
    auto_adjust : bool
        If True, yfinance adjusts OHLC for splits/dividends and drops Adj Close.
        Default False so we keep both Close and Adj Close explicit.
    """
    tickers = _normalize_tickers(tickers)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        path = _cache_path(ticker, start, end, interval)
        if cache and path.exists():
            logger.info("Loading cached OHLCV for %s from %s", ticker, path)
            df = pd.read_parquet(path)
        else:
            logger.info("Downloading OHLCV for %s (%s → %s)", ticker, start, end or "today")
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                interval=interval,
                auto_adjust=auto_adjust,
                progress=False,
                threads=False,
            )
            if raw.empty:
                logger.warning("No data returned for %s", ticker)
                continue

            # yfinance may return MultiIndex columns even for a single ticker
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]

            df = raw.copy()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df.index.name = "Date"
            df["Ticker"] = ticker

            # Ensure expected columns exist
            for col in OHLCV_COLS:
                if col not in df.columns and not (col == "Adj Close" and auto_adjust):
                    # Some intervals omit Adj Close when auto_adjust=True
                    if col == "Adj Close" and "Close" in df.columns:
                        df["Adj Close"] = df["Close"]
                    else:
                        raise ValueError(f"Missing column {col} for {ticker}")

            keep = [c for c in OHLCV_COLS if c in df.columns] + ["Ticker"]
            df = df[keep]

            if cache:
                df.to_parquet(path)
                logger.info("Cached %s → %s", ticker, path)

        frames.append(df)

    if not frames:
        raise RuntimeError("No OHLCV data downloaded for any ticker.")

    out = pd.concat(frames, axis=0)
    out = out.reset_index().set_index(["Date", "Ticker"]).sort_index()
    return out


def load_or_download(
    tickers: Union[str, Sequence[str]],
    start: str = "2015-01-01",
    end: Optional[str] = None,
    interval: str = "1d",
    cache: bool = True,
) -> pd.DataFrame:
    """Convenience wrapper used by the CLI pipeline."""
    return download_ohlcv(
        tickers=tickers,
        start=start,
        end=end,
        interval=interval,
        cache=cache,
    )


def get_single_ticker(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Extract a single-ticker frame with a DatetimeIndex."""
    ticker = ticker.upper()
    if isinstance(df.index, pd.MultiIndex):
        sub = df.xs(ticker, level="Ticker").copy()
    else:
        sub = df.loc[df.get("Ticker", ticker) == ticker].copy()
        if "Ticker" in sub.columns:
            sub = sub.drop(columns=["Ticker"])
    sub.index = pd.to_datetime(sub.index)
    return sub.sort_index()


def list_available_tickers(df: pd.DataFrame) -> list[str]:
    if isinstance(df.index, pd.MultiIndex) and "Ticker" in df.index.names:
        return sorted(df.index.get_level_values("Ticker").unique().tolist())
    if "Ticker" in df.columns:
        return sorted(df["Ticker"].unique().tolist())
    return []


# Stub for future fundamental / macro loaders (opt-in only).
def download_fundamentals(tickers: Iterable[str]) -> pd.DataFrame:
    """
    Placeholder for quarterly fundamentals.

    Intentionally not wired into the default pipeline to avoid point-in-time
    leakage (yfinance fundamentals are often as-of latest, not filing date).
    """
    raise NotImplementedError(
        "Fundamentals are disabled by default. Implement a point-in-time "
        "source before enabling include_fundamentals."
    )


def download_macro(start: str, end: Optional[str] = None) -> pd.DataFrame:
    """
    Placeholder for macro series (rates, VIX, etc.).

    When implementing, ensure series are lagged to publication / availability
    dates, not calendar dates of the economic event alone.
    """
    raise NotImplementedError(
        "Macro features are disabled by default. Add availability-date lagging "
        "before enabling include_macro."
    )
