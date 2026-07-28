# Stock Return Prediction Research Pipeline

A modular Python research framework for **daily equity return / direction prediction** with an emphasis on scientific honesty:

- Walk-forward (expanding / rolling) validation only — **never** shuffled k-fold
- Causal price/volume features (no lookahead)
- Naive + buy-and-hold baselines so you can tell if a model adds anything
- Experiment logging to CSV + SQLite

> **Reality check:** Short-horizon equity returns are extremely noisy. Most models will **not** beat simple baselines out of sample once costs and multiple-testing are considered. This repo is built to help you discover that quickly and correctly — not to sell a backtest.

## Defaults (change via config / CLI)

| Setting | Default |
|--------|---------|
| Tickers | `SPY, AAPL, MSFT, GOOGL, AMZN` |
| History | `2015-01-01` → today (daily) |
| Target | 1-day forward simple return (`horizon: 1`) |
| Task | `regression` (also supports `classification`) |
| Validation | Expanding window, min train ≈ 2y, test ≈ 1q |

## Project layout

```
data/               # raw + processed (gitignored)
src/
  data_loader.py    # yfinance OHLCV download + cache
  features.py       # ~20 causal technical features
  labels.py         # forward return / direction targets
  models.py         # naive, ridge/logistic, XGBoost, LightGBM (+ LSTM stub)
  backtest.py       # walk-forward splitter + runner
  evaluate.py       # IC, Sharpe, drawdown, hit-rate, vs buy&hold
  experiment_log.py # CSV + SQLite run logging
  main.py           # CLI
configs/default.yaml
notebooks/          # EDA / experiments
tests/              # lookahead + walk-forward unit tests
experiments/        # run logs & predictions
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the pipeline

```bash
# Default config (ridge + naive comparison)
python -m src.main --config configs/default.yaml

# Custom tickers / horizon / model
python -m src.main --tickers SPY,QQQ --horizon 5 --model xgboost --task regression

# Direction classification
python -m src.main --task classification --model logistic --horizon 1

# Naive baseline only
python -m src.main --model naive_persist
```

Artifacts:

- `experiments/runs.csv` / `experiments/runs.sqlite` — configs, features, metrics
- `experiments/predictions_<run_id>.csv` — fold-level predictions

## Walk-forward validation

```
|-------- train (past only) --------| purge | embargo |-- test (future) --|
```

- Train end **strictly before** test start
- For `horizon > 1`, purge is auto-raised to `horizon - 1` to reduce overlapping-label leakage
- No shuffling, no random CV

## Features (price/volume only)

Lagged returns, SMA/EMA distances, RSI, MACD, Bollinger %B/bandwidth, ATR, stochastic, realized vol, volume ratios, OBV changes, high-low range.

Fundamentals / macro are **stubbed and disabled** until you wire a true point-in-time source (yfinance fundamentals are easy to leak).

## Models

| Name | Notes |
|------|--------|
| `naive_persist` | Predict yesterday's return / direction continues |
| `ridge` / `logistic` | Linear baselines with train-fold scaling |
| `xgboost` / `lightgbm` | Gradient boosting |
| `lstm` | Stub only — implement after tabular baselines fail productively |

Swap models via `--model` without changing the pipeline.

## Tests (lookahead guards)

```bash
pytest tests/ -v
```

Key tests:

- Feature values on date `t` are unchanged when future rows after `t` are deleted
- Walk-forward folds never train on timestamps ≥ test start
- Purge/embargo gaps are enforced

## What “good” looks like

Before claiming edge, require **walk-forward** evidence that the model beats:

1. `naive_persist` (IC / hit-rate / strategy Sharpe), and
2. buy-and-hold on the same dates,

with a simple long/flat rule, preferably after costs. If it does not, the honest conclusion is: **no demonstrated predictive value**.

## License

Research / educational use. Not investment advice.
