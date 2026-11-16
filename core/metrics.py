"""core/metrics.py — forecast accuracy metrics.

Conventions
-----------
* MAE / RMSE are in the units of the target.
* MAPE and Directional Accuracy are percentages (0-100).
* MASE is unit-free: the model's MAE divided by the MAE of a *seasonal naive*
  forecast measured on the training data. MASE < 1 means "better than seasonal naive".

Long-format frames used here
----------------------------
cv     : unique_id, ds, cutoff, model, y, yhat      (one row per model x series x test step)
train  : unique_id, ds, y                            (the FULL history, including the test period:
                                                              needed for the previous actual of each test step)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Models that are "baselines": a real model must beat these to be worth using.
BASELINE_MODELS = ("Naive", "SeasonalNaive", "RandomWalkWithDrift", "HistoricAverage")
REFERENCE_MODEL = "SeasonalNaive"


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


# --------------------------------------------------------------------------- scalar metrics
def mae(y, yhat) -> float:
    y, yhat = _arr(y), _arr(yhat)
    return float(np.mean(np.abs(y - yhat)))


def rmse(y, yhat) -> float:
    y, yhat = _arr(y), _arr(yhat)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mape(y, yhat) -> float:
    """Mean absolute percentage error in %. Rows where the actual is 0 are skipped."""
    y, yhat = _arr(y), _arr(yhat)
    keep = y != 0
    if not keep.any():
        return float("nan")
    return float(np.mean(np.abs((y[keep] - yhat[keep]) / y[keep])) * 100)


def seasonal_naive_scale(y_train, season_length: int) -> float:
    """Mean |y_t - y_{t-m}| over the training data: the error a seasonal naive makes in-sample."""
    y = _arr(y_train)
    m = max(1, int(season_length))
    if len(y) <= m:
        return float("nan")
    return float(np.mean(np.abs(y[m:] - y[:-m])))


def mase(y, yhat, y_train, season_length: int) -> float:
    scale = seasonal_naive_scale(y_train, season_length)
    if not np.isfinite(scale) or scale == 0:
        return float("nan")
    return mae(y, yhat) / scale


def directional_accuracy(y, yhat, y_prev) -> float:
    """% of steps where the forecast gets the direction of change right.

    Direction is measured against the previous actual value:
        sign(yhat - y_prev) == sign(y - y_prev)
    Steps with no previous actual (NaN) are ignored.
    """
    y, yhat, y_prev = _arr(y), _arr(yhat), _arr(y_prev)
    keep = ~np.isnan(y_prev)
    if not keep.any():
        return float("nan")
    hit = np.sign(yhat[keep] - y_prev[keep]) == np.sign(y[keep] - y_prev[keep])
    return float(np.mean(hit) * 100)


# --------------------------------------------------------------------------- leaderboard
def add_prev_actual(cv: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Attach `y_prev` = the actual value one step before each test row (from the full history)."""
    hist = train[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"]).copy()
    hist["y_prev"] = hist.groupby("unique_id")["y"].shift(1)
    return cv.drop(columns=["y_prev"], errors="ignore").merge(
        hist[["unique_id", "ds", "y_prev"]], on=["unique_id", "ds"], how="left"
    )


def leaderboard(
    cv: pd.DataFrame,
    train: pd.DataFrame,
    season_length: int,
    baseline_models=BASELINE_MODELS,
    reference: str = REFERENCE_MODEL,
) -> pd.DataFrame:
    """Aggregate a cross-validation frame into one row per model.

    Columns: model, MAE, RMSE, MAPE, MASE, DirAcc, lift_vs_snaive, beats_baseline, rank, n_obs.
      lift_vs_snaive : % improvement of MASE over the SeasonalNaive model (0 for SeasonalNaive itself)
      beats_baseline : True when a non-baseline model has a lower MASE than the best baseline
    """
    cv = add_prev_actual(cv, train)

    # Per-series MASE scale, computed only on data up to the series' first cutoff (no peeking).
    first_cut = cv.groupby("unique_id")["cutoff"].min()
    scales = {}
    for uid, cut in first_cut.items():
        hist = train.loc[(train["unique_id"] == uid) & (train["ds"] <= cut), "y"]
        scales[uid] = seasonal_naive_scale(hist, season_length)
    cv = cv.assign(
        err=cv["yhat"] - cv["y"],
        scale=cv["unique_id"].map(scales),
    )
    cv["abs_err"] = cv["err"].abs()
    cv["sq_err"] = cv["err"] ** 2
    cv["scaled_abs"] = np.where(cv["scale"] > 0, cv["abs_err"] / cv["scale"], np.nan)
    cv["ape"] = np.where(cv["y"] != 0, cv["abs_err"] / cv["y"].abs() * 100, np.nan)
    has_prev = cv["y_prev"].notna()
    cv["dir_hit"] = np.where(
        has_prev,
        (np.sign(cv["yhat"] - cv["y_prev"]) == np.sign(cv["y"] - cv["y_prev"])).astype(float) * 100,
        np.nan,
    )

    lb = cv.groupby("model").agg(
        MAE=("abs_err", "mean"),
        RMSE=("sq_err", lambda s: float(np.sqrt(s.mean()))),
        MAPE=("ape", "mean"),
        MASE=("scaled_abs", "mean"),
        DirAcc=("dir_hit", "mean"),
        n_obs=("abs_err", "size"),
    ).reset_index()

    ref = lb.loc[lb["model"] == reference, "MASE"]
    if len(ref) and np.isfinite(ref.iloc[0]) and ref.iloc[0] > 0:
        lb["lift_vs_snaive"] = (1 - lb["MASE"] / ref.iloc[0]) * 100
    else:
        lb["lift_vs_snaive"] = np.nan

    is_base = lb["model"].isin(baseline_models)
    best_base = lb.loc[is_base, "MASE"].min() if is_base.any() else np.nan
    lb["beats_baseline"] = (~is_base) & (lb["MASE"] < best_base)

    lb = lb.sort_values("MASE", na_position="last").reset_index(drop=True)
    lb.insert(0, "rank", np.arange(1, len(lb) + 1))
    return lb
