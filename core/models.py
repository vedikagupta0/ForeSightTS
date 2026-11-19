"""core/models.py — every forecaster behind one interface, plus resource profiling.

Tiers (the `tier` label groups models in the UI and on the leaderboard)
  baseline  : Naive, SeasonalNaive, RandomWalkWithDrift, HistoricAverage     (always run)
  classical : AutoETS, AutoARIMA, AutoTheta                                  (statsforecast)
  ml        : LinearRegression, Ridge, RandomForest, XGBoost, LightGBM       (on features.py output)
  deep      : MLP, N-BEATS, LSTM                                             (coming soon - disabled)

Interface (long frames [unique_id, ds, y]):
  model.fit(df)            -> model
  model.predict(h, levels) -> [unique_id, ds, yhat, lo80, hi80, lo95, hi95]
"""
from __future__ import annotations

import pickle
import threading
import time
import tracemalloc
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from . import features
from .features import FeatureConfig

# --------------------------------------------------------------------------- catalogue (drives the UI)
CATALOG = {
    "Naive":               ("baseline",  True,  "Repeats the last observed value."),
    "SeasonalNaive":       ("baseline",  True,  "Repeats the value from one season ago."),
    "RandomWalkWithDrift": ("baseline",  True,  "Last value plus the average historical change per step."),
    "HistoricAverage":     ("baseline",  True,  "The mean of all history as a flat line."),
    "AutoETS":             ("classical", True,  "Exponential smoothing; trend/seasonality chosen automatically."),
    "AutoARIMA":           ("classical", True,  "ARIMA with orders chosen automatically."),
    "AutoTheta":           ("classical", True,  "Trend line + short-term movement, forecast separately."),
    "LinearRegression":    ("ml",        True,  "Linear model on lag / rolling / calendar features."),
    "Ridge":               ("ml",        True,  "Linear model with L2 regularisation."),
    "RandomForest":        ("ml",        True,  "Averaged decision trees on the same features."),
    "XGBoost":             ("ml",        True,  "Gradient-boosted trees."),
    "LightGBM":            ("ml",        True,  "Fast gradient-boosted trees."),
    "MLP":                 ("deep",      False, "Coming soon."),
    "N-BEATS":             ("deep",      False, "Coming soon."),
    "LSTM":                ("deep",      False, "Coming soon."),
}
BASELINES = tuple(n for n, (t, _, _) in CATALOG.items() if t == "baseline")
DEFAULT_MODELS = BASELINES + ("AutoETS", "AutoTheta", "Ridge", "XGBoost", "LightGBM")


def safe_season_length(season_length: int, min_len: int) -> int:
    """A seasonal model needs at least two full seasons; otherwise treat the data as non-seasonal."""
    return season_length if min_len >= 2 * season_length else 1


def warm_up() -> None:
    """Fit every statsforecast model once on a tiny series so numba compiles its kernels now.

    Without this, the first model profiled is charged for JIT compile time and import memory.
    """
    ts = pd.DataFrame({"unique_id": "warm", "ds": pd.date_range("2020-01-01", periods=60, freq="D"),
                       "y": (np.arange(60) % 7) + 10.0})
    for name, (tier, available, _) in CATALOG.items():
        if available and tier in ("baseline", "classical"):
            try:
                StatsForecastModel(name, "D", 2).fit(ts).predict(2)
            except Exception:
                pass


# --------------------------------------------------------------------------- resource profile
@dataclass
class ResourceStats:
    fit_seconds: float = 0.0
    predict_seconds: float = 0.0
    peak_ram_mb: float = 0.0
    size_kb: float = 0.0
    n_params: Optional[int] = None


class _PeakMemory:
    """Peak extra memory used inside the `with` block, in MB.

    Samples the process RSS every few ms (psutil) so native memory from LightGBM/XGBoost is counted.
    It is approximate: very short spikes can be missed. Falls back to tracemalloc (Python-side only).
    """

    def __enter__(self):
        self.peak_mb = 0.0
        self._stop = threading.Event()
        try:
            import psutil
            self._proc = psutil.Process()
            self._base = self._proc.memory_info().rss
            self._peak = self._base
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
            self._mode = "rss"
        except Exception:
            tracemalloc.start()
            self._mode = "tracemalloc"
        return self

    def _sample(self):
        while not self._stop.is_set():
            self._peak = max(self._peak, self._proc.memory_info().rss)
            self._stop.wait(0.005)

    def __exit__(self, *exc):
        if self._mode == "rss":
            self._stop.set()
            self._thread.join()
            self._peak = max(self._peak, self._proc.memory_info().rss)
            self.peak_mb = max(0.0, (self._peak - self._base) / 1e6)
        else:
            self.peak_mb = tracemalloc.get_traced_memory()[1] / 1e6
            tracemalloc.stop()
        return False


def profile_model(model: "BaseForecaster", train: pd.DataFrame, h: int,
                  levels: Sequence[int] = (80, 95)) -> tuple:
    """Fit + predict once and measure the cost. Returns (forecast_df, ResourceStats)."""
    stats = ResourceStats()
    with _PeakMemory() as mem:
        t0 = time.perf_counter()
        model.fit(train)
        stats.fit_seconds = time.perf_counter() - t0
        t1 = time.perf_counter()
        fc = model.predict(h, levels)
        stats.predict_seconds = time.perf_counter() - t1
    stats.peak_ram_mb = mem.peak_mb
    try:
        stats.size_kb = len(pickle.dumps(model)) / 1024
    except Exception:
        stats.size_kb = float("nan")
    stats.n_params = model.n_params()
    return fc, stats


# --------------------------------------------------------------------------- base class
class BaseForecaster(ABC):
    tier: str = "baseline"
    available: bool = True

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> "BaseForecaster":
        ...

    @abstractmethod
    def predict(self, h: int, levels: Sequence[int] = (80, 95)) -> pd.DataFrame:
        ...

    def n_params(self) -> Optional[int]:
        return None


# --------------------------------------------------------------------------- statsforecast models
def build_sf_model(name: str, season_length: int):
    """A fresh statsforecast model instance (also used by backtest for cross_validation)."""
    from statsforecast.models import (AutoARIMA, AutoETS, AutoTheta, HistoricAverage, Naive,
                                      RandomWalkWithDrift, SeasonalNaive)
    m = max(1, int(season_length))
    if name == "Naive":
        return Naive(alias=name)
    if name == "SeasonalNaive":
        return SeasonalNaive(season_length=m, alias=name)
    if name == "RandomWalkWithDrift":
        return RandomWalkWithDrift(alias=name)
    if name == "HistoricAverage":
        return HistoricAverage(alias=name)
    if name == "AutoETS":
        return AutoETS(season_length=m, alias=name)
    if name == "AutoARIMA":
        return AutoARIMA(season_length=m, alias=name)
    if name == "AutoTheta":
        return AutoTheta(season_length=m, alias=name)
    raise ValueError(f"Unknown statsforecast model {name!r}")


class StatsForecastModel(BaseForecaster):
    def __init__(self, name: str, freq: str, season_length: int):
        super().__init__(name)
        self.tier = CATALOG[name][0]
        self.freq, self.season_length = freq, season_length
        self._sf = None

    def build(self):
        return build_sf_model(self.name, self.season_length)

    def fit(self, df):
        from statsforecast import StatsForecast
        self._sf = StatsForecast(models=[self.build()], freq=self.freq, n_jobs=1)
        self._sf.fit(df[["unique_id", "ds", "y"]])
        return self

    def predict(self, h, levels=(80, 95)):
        out = self._sf.predict(h=h, level=list(levels))
        if "unique_id" not in out.columns:
            out = out.reset_index()
        rename = {self.name: "yhat"}
        for L in levels:
            rename[f"{self.name}-lo-{L}"] = f"lo{L}"
            rename[f"{self.name}-hi-{L}"] = f"hi{L}"
        return out.rename(columns=rename)[["unique_id", "ds", "yhat"] + [f"{p}{L}" for L in levels for p in ("lo", "hi")]]


# --------------------------------------------------------------------------- ML models
def make_estimator(name: str):
    if name == "LinearRegression":
        from sklearn.linear_model import LinearRegression
        return LinearRegression()
    if name == "Ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=1.0)
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5,
                                     n_jobs=1, random_state=0)
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                            colsample_bytree=0.8, n_jobs=1, random_state=0, verbosity=0)
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1,
                             n_jobs=1)
    raise ValueError(f"Unknown ML model {name!r}")


LINEAR_MODELS = ("LinearRegression", "Ridge")


def _design(X: pd.DataFrame, linear: bool) -> pd.DataFrame:
    """Linear models cannot use 'day-of-week = 5' as a number; give them one-hot calendar columns.
    Tree models split on the raw numbers, so they get X unchanged."""
    if not linear:
        return X
    X = X.copy()
    for col, values in (("dow", range(1, 8)), ("month", range(1, 13))):
        for v in values:
            X[f"{col}_{v}"] = (X[col] == v).astype(float)
    return X.drop(columns=["dow", "month", "week_of_year", "day_of_month", "hour_of_day"])


class MLForecaster(BaseForecaster):
    """One *global* model over all series, predicting step by step (recursive).

    * Each series is divided by its mean |y| so series of different size can share one model.
    * Prediction intervals come from out-of-sample one-step residuals (last 20% of the training
      period), widened by sqrt(step) for longer horizons. This is an approximation, not a guarantee.
    """
    tier = "ml"

    def __init__(self, name: str, freq: str, season_length: int,
                 cfg: Optional[FeatureConfig] = None, calibrate: bool = True):
        super().__init__(name)
        self.freq, self.season_length = freq, season_length
        self.cfg, self.calibrate = cfg, calibrate

    def fit(self, df):
        df = df[["unique_id", "ds", "y"]].copy()
        self._offset = pd.tseries.frequencies.to_offset(self.freq)
        scale = df.groupby("unique_id")["y"].apply(lambda s: float(np.nanmean(np.abs(s))))
        self.scale_ = scale.where(scale > 0, 1.0)
        self.nonneg_ = bool((df["y"].dropna() >= 0).all())
        df["y"] = df["y"] / df["unique_id"].map(self.scale_)

        min_len = int(df.groupby("unique_id").size().min())
        self.cfg_ = self.cfg or FeatureConfig.default(self.season_length, min_len)
        feats, _ = features.build(df, self.cfg_, dropna=True)
        if len(feats) < 10:
            raise ValueError("Not enough history to build features for this model; try fewer/shorter lags.")
        names = self.cfg_.feature_names()
        self.linear_ = self.name in LINEAR_MODELS
        X, y = _design(feats[names], self.linear_), feats["y"]

        self.resid_ = None
        days = np.sort(feats["ds"].unique())
        if self.calibrate and len(days) >= 10:
            cut = days[int(len(days) * 0.8)]
            tr = (feats["ds"] <= cut).to_numpy()
            if tr.sum() >= 10 and (~tr).sum() >= 5:
                est = make_estimator(self.name).fit(X[tr], y[tr])
                self.resid_ = (y[~tr] - est.predict(X[~tr])).to_numpy()
        self.est_ = make_estimator(self.name).fit(X, y)
        if self.resid_ is None:                       # too little data: fall back to in-sample residuals
            self.resid_ = (y - self.est_.predict(X)).to_numpy()

        keep = self.cfg_.lookback + 2
        self.history_ = df.sort_values(["unique_id", "ds"]).groupby("unique_id", group_keys=False).tail(keep)
        return self

    def predict(self, h, levels=(80, 95)):
        names = self.cfg_.feature_names()
        hist = self.history_.copy()
        cur = hist.groupby("unique_id")["ds"].max()
        rows = []
        for step in range(1, h + 1):
            nxt = cur + self._offset
            new = pd.DataFrame({"unique_id": cur.index, "ds": nxt.to_numpy(), "y": np.nan})
            feats, _ = features.build(pd.concat([hist, new], ignore_index=True), self.cfg_, dropna=False)
            sel = new[["unique_id", "ds"]].merge(feats, on=["unique_id", "ds"], how="left")
            X = _design(sel[names], self.linear_)
            ok = X.notna().all(axis=1).to_numpy()
            pred = np.full(len(sel), np.nan)
            if ok.any():
                pred[ok] = self.est_.predict(X[ok])
            if (~ok).any():                           # not enough history for this series: carry last value
                last = hist.groupby("unique_id")["y"].last().reindex(sel["unique_id"]).to_numpy()
                pred[~ok] = last[~ok]
            new["y"] = pred
            rows.append(new.assign(step=step))
            hist = pd.concat([hist, new], ignore_index=True)
            hist = hist.groupby("unique_id", group_keys=False).tail(self.cfg_.lookback + 2)
            cur = nxt

        out = pd.concat(rows, ignore_index=True).rename(columns={"y": "yhat_s"})
        scale = out["unique_id"].map(self.scale_).to_numpy()
        root = np.sqrt(out["step"].to_numpy())
        out["yhat"] = out["yhat_s"].to_numpy() * scale
        for L in levels:
            a = (1 - L / 100) / 2
            q_lo = min(float(np.quantile(self.resid_, a)), 0.0)         # keep lo <= yhat <= hi
            q_hi = max(float(np.quantile(self.resid_, 1 - a)), 0.0)
            out[f"lo{L}"] = (out["yhat_s"].to_numpy() + q_lo * root) * scale
            out[f"hi{L}"] = (out["yhat_s"].to_numpy() + q_hi * root) * scale
        cols = ["yhat"] + [f"{p}{L}" for L in levels for p in ("lo", "hi")]
        if self.nonneg_:
            out[cols] = out[cols].clip(lower=0)
        return out[["unique_id", "ds"] + cols]

    def n_params(self) -> Optional[int]:
        est = getattr(self, "est_", None)
        try:
            if hasattr(est, "coef_"):
                return int(np.size(est.coef_) + 1)
            if hasattr(est, "estimators_"):                 # random forest: total tree nodes
                return int(sum(e.tree_.node_count for e in est.estimators_))
            if hasattr(est, "booster_"):                    # lightgbm
                return int(len(est.booster_.trees_to_dataframe()))
            if hasattr(est, "get_booster"):                 # xgboost
                return int(len(est.get_booster().trees_to_dataframe()))
        except Exception:
            return None
        return None


# --------------------------------------------------------------------------- deep (placeholder)
class DeepForecaster(BaseForecaster):
    tier = "deep"
    available = False

    def fit(self, df):
        raise NotImplementedError(f"{self.name} is coming soon.")

    def predict(self, h, levels=(80, 95)):
        raise NotImplementedError(f"{self.name} is coming soon.")


# --------------------------------------------------------------------------- factory
def get_models(freq: str, season_length: int, names: Optional[Sequence[str]] = None) -> list:
    """Build the chosen models. Baselines are always included; unavailable (deep) models are skipped."""
    chosen = list(dict.fromkeys(list(BASELINES) + list(names if names is not None else DEFAULT_MODELS)))
    models = []
    for n in chosen:
        if n not in CATALOG:
            raise ValueError(f"Unknown model {n!r}")
        tier, available, _ = CATALOG[n]
        if not available:
            continue
        if tier in ("baseline", "classical"):
            models.append(StatsForecastModel(n, freq, season_length))
        else:
            models.append(MLForecaster(n, freq, season_length))
    return models
