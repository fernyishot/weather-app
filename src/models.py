"""
models.py
---------
Swappable model adapters sharing a common fit/predict interface.

Baselines included first:
- NaivePersistModel: predict that yesterday's return/direction repeats
- Ridge / Logistic regression (sklearn)
- XGBoost / LightGBM gradient boosting

Optional deep learning stubs (LSTM / TFT) are intentionally not implemented
until tabular baselines are rigorously evaluated — adding capacity before
proving signal usually increases overfitting, not Sharpe.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class BaseModel(ABC):
    """Minimal interface so the walk-forward loop can swap models freely."""

    name: str = "base"

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any) -> "BaseModel":
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ...

    def get_params(self) -> dict:
        return {"name": self.name}


class NaivePersistModel(BaseModel):
    """
    Naive baseline: predict that the most recent observed 1-day return
    (feature `ret_1d` if present, else last training y for classification
    persistence) continues.

    For regression: y_hat_t = ret_1d_t  (yesterday→today return as forecast of today→tomorrow)
    For classification: y_hat_t = 1{ret_1d_t > 0}
    """

    name = "naive_persist"

    def __init__(self, task: str = "regression", feature_col: str = "ret_1d"):
        self.task = task
        self.feature_col = feature_col
        self._fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any) -> "NaivePersistModel":
        if self.feature_col not in X.columns:
            raise ValueError(
                f"NaivePersistModel requires feature '{self.feature_col}' in X. "
                f"Available: {list(X.columns)[:10]}..."
            )
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted")
        raw = X[self.feature_col].to_numpy(dtype=float)
        if self.task == "classification":
            return (raw > 0).astype(float)
        return raw

    def get_params(self) -> dict:
        return {"name": self.name, "task": self.task, "feature_col": self.feature_col}


class SklearnPipelineModel(BaseModel):
    """Wrap a sklearn estimator; optionally scale features using train fold only."""

    def __init__(self, name: str, estimator, scale: bool = True):
        self.name = name
        self.scale = scale
        self.estimator = estimator
        self.pipeline: Optional[Pipeline] = None

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any) -> "SklearnPipelineModel":
        steps = []
        if self.scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", self.estimator))
        self.pipeline = Pipeline(steps)
        self.pipeline.fit(X.to_numpy(dtype=float), y.to_numpy())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Model not fitted")
        return np.asarray(self.pipeline.predict(X.to_numpy(dtype=float))).ravel()

    def get_params(self) -> dict:
        params = {"name": self.name, "scale": self.scale}
        if hasattr(self.estimator, "get_params"):
            params["estimator"] = self.estimator.get_params()
        return params


class RidgeModel(SklearnPipelineModel):
    name = "ridge"

    def __init__(self, alpha: float = 1.0, **kwargs):
        super().__init__(
            name="ridge",
            estimator=Ridge(alpha=alpha, **kwargs),
            scale=True,
        )


class LogisticModel(SklearnPipelineModel):
    name = "logistic"

    def __init__(self, C: float = 1.0, max_iter: int = 1000, **kwargs):
        super().__init__(
            name="logistic",
            estimator=LogisticRegression(C=C, max_iter=max_iter, **kwargs),
            scale=True,
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Model not fitted")
        return np.asarray(self.pipeline.predict_proba(X.to_numpy(dtype=float)))


class XGBoostModel(BaseModel):
    name = "xgboost"

    def __init__(self, task: str = "regression", **params):
        self.task = task
        self.params = params
        self.model_ = None

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any) -> "XGBoostModel":
        import xgboost as xgb

        defaults = dict(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=1,
        )
        defaults.update(self.params)
        if self.task == "classification":
            self.model_ = xgb.XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                **defaults,
            )
        else:
            self.model_ = xgb.XGBRegressor(
                objective="reg:squarederror",
                **defaults,
            )
        self.model_.fit(X.to_numpy(dtype=float), y.to_numpy(), **kwargs)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model not fitted")
        return np.asarray(self.model_.predict(X.to_numpy(dtype=float))).ravel()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model not fitted")
        if self.task != "classification":
            raise AttributeError("predict_proba only for classification")
        return np.asarray(self.model_.predict_proba(X.to_numpy(dtype=float)))

    def get_params(self) -> dict:
        return {"name": self.name, "task": self.task, **self.params}


class LightGBMModel(BaseModel):
    name = "lightgbm"

    def __init__(self, task: str = "regression", **params):
        self.task = task
        self.params = params
        self.model_ = None

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any) -> "LightGBMModel":
        import lightgbm as lgb

        defaults = dict(
            n_estimators=200,
            max_depth=-1,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
        defaults.update(self.params)
        if self.task == "classification":
            self.model_ = lgb.LGBMClassifier(objective="binary", **defaults)
        else:
            self.model_ = lgb.LGBMRegressor(objective="regression", **defaults)
        self.model_.fit(X.to_numpy(dtype=float), y.to_numpy(), **kwargs)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model not fitted")
        return np.asarray(self.model_.predict(X.to_numpy(dtype=float))).ravel()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model not fitted")
        if self.task != "classification":
            raise AttributeError("predict_proba only for classification")
        return np.asarray(self.model_.predict_proba(X.to_numpy(dtype=float)))

    def get_params(self) -> dict:
        return {"name": self.name, "task": self.task, **self.params}


class LSTMStubModel(BaseModel):
    """
    Placeholder for a future sequence model.

    Do not use until tabular baselines are beaten under walk-forward validation.
    """

    name = "lstm_stub"

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any) -> "LSTMStubModel":
        raise NotImplementedError(
            "LSTM not implemented yet. Establish leakage-free tabular baselines first."
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError("LSTM not implemented yet.")


def make_model(name: str, task: str = "regression", params: Optional[dict] = None) -> BaseModel:
    """Factory used by the CLI / pipeline."""
    params = dict(params or {})
    name = name.lower().strip()

    if name in {"naive", "naive_persist", "persist"}:
        return NaivePersistModel(task=task, **{k: v for k, v in params.items() if k in {"feature_col"}})
    if name in {"ridge", "linear"}:
        if task == "classification":
            return LogisticModel(**params)
        return RidgeModel(**params)
    if name in {"logistic", "logit"}:
        return LogisticModel(**params)
    if name in {"xgboost", "xgb"}:
        return XGBoostModel(task=task, **params)
    if name in {"lightgbm", "lgbm", "lgb"}:
        return LightGBMModel(task=task, **params)
    if name in {"lstm", "lstm_stub"}:
        return LSTMStubModel()
    raise ValueError(
        f"Unknown model '{name}'. Choose from: naive_persist, ridge, logistic, xgboost, lightgbm"
    )
