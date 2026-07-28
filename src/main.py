"""
main.py
-------
CLI entrypoint for the end-to-end research pipeline.

Example
-------
python -m src.main --config configs/default.yaml --model ridge
python -m src.main --tickers SPY,AAPL --horizon 5 --model naive_persist
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml

from src.backtest import WalkForwardConfig, run_walk_forward
from src.data_loader import get_single_ticker, load_or_download
from src.evaluate import compare_to_naive, evaluate_predictions
from src.experiment_log import log_experiment
from src.features import build_features
from src.labels import align_features_and_labels, build_labels
from src.models import make_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("main")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Optional[str]) -> dict[str, Any]:
    cfg_path = Path(path) if path else PROJECT_ROOT / "configs" / "default.yaml"
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def merge_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    if args.tickers:
        cfg.setdefault("data", {})["tickers"] = [t.strip().upper() for t in args.tickers.split(",")]
    if args.start:
        cfg.setdefault("data", {})["start"] = args.start
    if args.end:
        cfg.setdefault("data", {})["end"] = args.end
    if args.horizon is not None:
        cfg.setdefault("labels", {})["horizon"] = args.horizon
    if args.task:
        cfg.setdefault("labels", {})["task"] = args.task
    if args.model:
        cfg.setdefault("model", {})["name"] = args.model
    if args.notes is not None:
        cfg.setdefault("experiment", {})["notes"] = args.notes
    return cfg


def run_ticker_pipeline(
    ohlcv_ticker: pd.DataFrame,
    ticker: str,
    cfg: dict,
    model_name: str,
) -> tuple[pd.DataFrame, dict]:
    feat_cfg = cfg.get("features", {})
    lab_cfg = cfg.get("labels", {})
    bt_cfg = cfg.get("backtest", {})
    ev_cfg = cfg.get("evaluation", {})
    task = lab_cfg.get("task", "regression")
    horizon = int(lab_cfg.get("horizon", 1))

    # Purge at least horizon-1 when labels overlap across consecutive days
    purge = int(bt_cfg.get("purge_periods", 0))
    if horizon > 1 and purge < horizon - 1:
        logger.info(
            "Auto-raising purge_periods from %s to %s for horizon=%s (overlapping labels)",
            purge,
            horizon - 1,
            horizon,
        )
        purge = horizon - 1

    features = build_features(
        ohlcv_ticker,
        rsi_period=int(feat_cfg.get("rsi_period", 14)),
        macd_fast=int(feat_cfg.get("macd_fast", 12)),
        macd_slow=int(feat_cfg.get("macd_slow", 26)),
        macd_signal=int(feat_cfg.get("macd_signal", 9)),
        ma_windows=feat_cfg.get("ma_windows"),
        vol_windows=feat_cfg.get("vol_windows"),
        return_lags=feat_cfg.get("return_lags"),
        volume_ma_windows=feat_cfg.get("volume_ma_windows"),
        include_fundamentals=bool(feat_cfg.get("include_fundamentals", False)),
        include_macro=bool(feat_cfg.get("include_macro", False)),
    )
    labels = build_labels(
        ohlcv_ticker,
        horizon=horizon,
        task=task,
        direction_threshold=float(lab_cfg.get("direction_threshold", 0.0)),
    )
    X, y_df = align_features_and_labels(features, labels)

    wf = WalkForwardConfig(
        scheme=bt_cfg.get("scheme", "expanding"),
        train_min_periods=int(bt_cfg.get("train_min_periods", 504)),
        test_periods=int(bt_cfg.get("test_periods", 63)),
        purge_periods=purge,
        embargo_periods=int(bt_cfg.get("embargo_periods", 0)),
        step=bt_cfg.get("step"),
        rolling_train_periods=bt_cfg.get("rolling_train_periods"),
    )

    model = make_model(model_name, task=task, params=cfg.get("model", {}).get("params") or {})
    result = run_walk_forward(
        X=X,
        y=y_df["y"],
        model=model,
        config=wf,
        y_direction=y_df["y_direction"],
        ticker=ticker,
    )
    pred_df = result.to_frame()
    # Attach realized forward returns for strategy metrics (needed for classification)
    y_ret_map = y_df["y_return"]
    pred_df["y_return"] = pred_df["date"].map(y_ret_map)

    metrics = evaluate_predictions(
        pred_df,
        task=task,
        risk_free_rate_annual=float(ev_cfg.get("risk_free_rate_annual", 0.0)),
        trading_days_per_year=int(ev_cfg.get("trading_days_per_year", 252)),
    )
    metrics["ticker"] = ticker
    metrics["model"] = model_name
    metrics["horizon"] = horizon
    metrics["task"] = task
    metrics["n_features"] = X.shape[1]
    return pred_df, metrics


def run_pipeline(cfg: dict) -> dict:
    data_cfg = cfg.get("data", {})
    tickers = data_cfg.get("tickers", ["SPY"])
    model_name = cfg.get("model", {}).get("name", "ridge")
    task = cfg.get("labels", {}).get("task", "regression")

    logger.info("Downloading/loading OHLCV for %s", tickers)
    ohlcv = load_or_download(
        tickers=tickers,
        start=data_cfg.get("start", "2015-01-01"),
        end=data_cfg.get("end"),
        interval=data_cfg.get("interval", "1d"),
        cache=bool(data_cfg.get("cache", True)),
    )

    all_preds = []
    all_metrics = []
    naive_metrics = []

    for ticker in tickers:
        logger.info("=== %s | model=%s ===", ticker, model_name)
        sub = get_single_ticker(ohlcv, ticker)
        pred_df, metrics = run_ticker_pipeline(sub, ticker, cfg, model_name)
        all_preds.append(pred_df)
        all_metrics.append(metrics)

        # Always run naive baseline on the same folds/features for comparison
        if model_name != "naive_persist":
            _, nmetrics = run_ticker_pipeline(sub, ticker, cfg, "naive_persist")
            naive_metrics.append(nmetrics)
            delta = compare_to_naive(metrics, nmetrics)
            metrics.update({f"vs_naive_{k}": v for k, v in delta.items()})
            logger.info(
                "%s metrics: IC=%.4f hit=%.3f sharpe=%.3f (buy&hold sharpe=%.3f)",
                ticker,
                metrics.get("ic_pearson", float("nan")),
                metrics.get("hit_rate", float("nan")),
                metrics.get("strategy_sharpe", float("nan")),
                metrics.get("buyhold_sharpe", float("nan")),
            )

    preds = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    # Aggregate metrics: mean across tickers for summary logging
    summary = {
        "tickers": ",".join(tickers),
        "model": model_name,
        "task": task,
        "horizon": cfg.get("labels", {}).get("horizon", 1),
    }
    numeric_keys = [
        "ic_pearson",
        "hit_rate",
        "rmse",
        "mae",
        "accuracy",
        "precision",
        "recall",
        "strategy_sharpe",
        "strategy_max_drawdown",
        "strategy_total_return",
        "buyhold_sharpe",
        "buyhold_max_drawdown",
        "buyhold_total_return",
        "excess_sharpe_vs_buyhold",
        "n_obs",
    ]
    for k in numeric_keys:
        vals = [m[k] for m in all_metrics if k in m and m[k] is not None]
        if vals:
            summary[f"mean_{k}"] = float(pd.Series(vals, dtype=float).mean())

    # Carry through vs_naive deltas if present
    for m in all_metrics:
        for k, v in m.items():
            if k.startswith("vs_naive_"):
                summary.setdefault(k, [])
                if isinstance(summary[k], list):
                    summary[k].append(v)
    for k, v in list(summary.items()):
        if isinstance(v, list) and v:
            summary[k] = float(pd.Series(v, dtype=float).mean())

    # Feature list from last ticker run (same config for all)
    feat_cfg = cfg.get("features", {})
    # Rebuild feature names without needing another download
    sample = get_single_ticker(ohlcv, tickers[0])
    feat_names = list(
        build_features(
            sample,
            rsi_period=int(feat_cfg.get("rsi_period", 14)),
            macd_fast=int(feat_cfg.get("macd_fast", 12)),
            macd_slow=int(feat_cfg.get("macd_slow", 26)),
            macd_signal=int(feat_cfg.get("macd_signal", 9)),
            ma_windows=feat_cfg.get("ma_windows"),
            vol_windows=feat_cfg.get("vol_windows"),
            return_lags=feat_cfg.get("return_lags"),
            volume_ma_windows=feat_cfg.get("volume_ma_windows"),
        ).columns
    )

    exp_cfg = cfg.get("experiment", {})
    run_id = log_experiment(
        config=cfg,
        metrics=summary,
        features_used=feat_names,
        log_path=exp_cfg.get("log_path"),
        notes=exp_cfg.get("notes", ""),
    )
    logger.info("Logged experiment run_id=%s", run_id)

    out_dir = PROJECT_ROOT / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"predictions_{run_id}.csv"
    preds.to_csv(pred_path, index=False)
    logger.info("Wrote predictions → %s", pred_path)

    print("\n=== Summary (mean across tickers) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(
        "\nDisclaimer: short-horizon equity prediction is extremely noisy. "
        "If the model does not clearly beat naive_persist and buy&hold under "
        "walk-forward validation, treat 'edge' as unproven."
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Walk-forward stock return prediction research pipeline")
    p.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    p.add_argument("--tickers", type=str, default=None, help="Comma-separated tickers")
    p.add_argument("--start", type=str, default=None)
    p.add_argument("--end", type=str, default=None)
    p.add_argument("--horizon", type=int, default=None, help="Forward return horizon in days")
    p.add_argument("--task", type=str, choices=["regression", "classification"], default=None)
    p.add_argument(
        "--model",
        type=str,
        default=None,
        help="naive_persist | ridge | logistic | xgboost | lightgbm",
    )
    p.add_argument("--notes", type=str, default=None)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    cfg = merge_cli_overrides(cfg, args)
    run_pipeline(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
