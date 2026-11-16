"""core/diagnostics.py — facts about each series. No opinions: llm.py turns these into words.

Per series: stationarity (ADF + KPSS), seasonality (STL), autocorrelation (ACF/PACF),
outliers (robust, on STL residuals) and trend. Every function tolerates short or constant
series and returns None for what it cannot compute instead of raising.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

MAX_SERIES = 50          
STRONG_SEASONALITY = 0.6   


def _clean(y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return y[~np.isnan(y)]


def stationarity(y) -> dict:
    """ADF (H0: non-stationary) and KPSS (H0: stationary) p-values plus a combined verdict."""
    y = _clean(y)
    out = {"adf_p": None, "kpss_p": None, "verdict": "unknown"}
    if len(y) < 12 or np.ptp(y) == 0:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out["adf_p"] = float(adfuller(y, autolag="AIC")[1])
        except Exception:
            pass
        try:
            out["kpss_p"] = float(kpss(y, regression="c", nlags="auto")[1])
        except Exception:
            pass
    a, k = out["adf_p"], out["kpss_p"]
    if a is not None and k is not None:
        if a < 0.05 and k > 0.05:
            out["verdict"] = "stationary"
        elif a >= 0.05 and k <= 0.05:
            out["verdict"] = "non_stationary"
        else:
            out["verdict"] = "inconclusive"
    return out


def _stl(y: np.ndarray, period: int):
    if period < 2 or len(y) < 2 * period:
        return None
    try:
        return STL(y, period=period, robust=True).fit()
    except Exception:
        return None


def seasonality(y, period: int) -> dict:
    """STL decomposition. strength = 1 - Var(resid) / Var(seasonal + resid), in [0, 1]."""
    y = _clean(y)
    res = _stl(y, period)
    if res is None:
        return {"period": period if period > 1 else None, "strength": None, "trend_strength": None}
    var_r = np.var(res.resid)
    s_strength = max(0.0, 1 - var_r / np.var(res.seasonal + res.resid)) if np.var(res.seasonal + res.resid) > 0 else 0.0
    t_strength = max(0.0, 1 - var_r / np.var(res.trend + res.resid)) if np.var(res.trend + res.resid) > 0 else 0.0
    return {"period": int(period), "strength": float(s_strength), "trend_strength": float(t_strength)}


def autocorr(y, nlags: int) -> dict:
    """ACF / PACF values and the lags outside the 95% band (+-1.96/sqrt(n))."""
    y = _clean(y)
    n = len(y)
    nlags = int(min(nlags, n // 2 - 1))
    if nlags < 2 or np.ptp(y) == 0:
        return {"acf": [], "pacf": [], "significant_lags": [], "band": None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = acf(y, nlags=nlags, fft=True)
        try:
            p = pacf(y, nlags=nlags, method="ywm")
        except Exception:
            p = np.full(nlags + 1, np.nan)
    band = 1.96 / np.sqrt(n)
    sig = [int(i) for i in range(1, nlags + 1) if abs(a[i]) > band]
    return {"acf": [float(v) for v in a], "pacf": [None if np.isnan(v) else float(v) for v in p],
            "significant_lags": sig, "band": float(band)}


def outliers(y, dates, period: int) -> dict:
    """Points far outside the typical residual (1.5 x IQR rule), after removing trend/seasonality."""
    yv = np.asarray(y, dtype=float)
    ok = ~np.isnan(yv)
    yy, dd = yv[ok], pd.DatetimeIndex(dates)[ok]
    res = _stl(yy, period)
    if res is not None:
        resid = res.resid
    else:                                   # fallback: distance from a rolling median
        w = 7 if len(yy) >= 14 else max(3, len(yy) // 2 | 1)
        resid = yy - pd.Series(yy).rolling(w, center=True, min_periods=1).median().to_numpy()
    if len(resid) < 8:
        return {"count": 0, "dates": []}
    q1, q3 = np.percentile(resid, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return {"count": 0, "dates": []}
    mask = (resid < q1 - 1.5 * iqr) | (resid > q3 + 1.5 * iqr)
    return {"count": int(mask.sum()), "dates": [d.strftime("%Y-%m-%d") for d in dd[mask][:20]]}


def trend(y) -> dict:
    """Least-squares slope, normalised by the mean level: fraction of the level gained per step."""
    y = _clean(y)
    if len(y) < 3:
        return {"slope_pct_per_step": None, "direction": "unknown"}
    slope = np.polyfit(np.arange(len(y)), y, 1)[0]
    level = np.mean(np.abs(y)) or 1.0
    pct = float(slope / level * 100)
    total = pct * len(y)                    
    direction = "flat" if abs(total) < 10 else ("up" if pct > 0 else "down")
    return {"slope_pct_per_step": pct, "direction": direction}


def diagnose_series(y, dates, season_length: int) -> dict:
    y = np.asarray(y, dtype=float)
    return {
        "n_obs": int(np.sum(~np.isnan(y))),
        "start": pd.Timestamp(np.min(dates)).strftime("%Y-%m-%d"),
        "end": pd.Timestamp(np.max(dates)).strftime("%Y-%m-%d"),
        "zero_share": float(np.mean(_clean(y) == 0)) if len(_clean(y)) else None,
        "stationarity": stationarity(y),
        "seasonality": seasonality(y, season_length),
        "autocorr": autocorr(y, nlags=min(2 * max(season_length, 7), 60)),
        "outliers": outliers(y, dates, season_length),
        "trend": trend(y),
    }


def run(long_df: pd.DataFrame, season_length: int, top_n: int = MAX_SERIES) -> dict:
    """Diagnose up to `top_n` series (largest total volume first). Returns {"series": {...}, "summary": {...}}."""
    volume = long_df.groupby("unique_id")["y"].apply(lambda s: float(np.nansum(np.abs(s))))
    chosen = list(volume.sort_values(ascending=False).head(top_n).index)
    series = {}
    for uid in chosen:
        g = long_df[long_df["unique_id"] == uid].sort_values("ds")
        series[str(uid)] = diagnose_series(g["y"].to_numpy(), g["ds"].to_numpy(), season_length)
    return {"series": series, "summary": summarize(series, season_length, total_series=long_df["unique_id"].nunique())}


def summarize(series: dict, season_length: int, total_series: Optional[int] = None) -> dict:
    n = len(series)
    strengths = [v["seasonality"]["strength"] for v in series.values() if v["seasonality"]["strength"] is not None]
    verdicts = [v["stationarity"]["verdict"] for v in series.values()]
    dirs = [v["trend"]["direction"] for v in series.values()]
    return {
        "n_series_total": total_series if total_series is not None else n,
        "n_series_diagnosed": n,
        "season_length": season_length,
        "n_strong_seasonality": int(sum(s >= STRONG_SEASONALITY for s in strengths)),
        "median_seasonal_strength": float(np.median(strengths)) if strengths else None,
        "n_non_stationary": int(sum(v == "non_stationary" for v in verdicts)),
        "n_stationary": int(sum(v == "stationary" for v in verdicts)),
        "n_with_outliers": int(sum(v["outliers"]["count"] > 0 for v in series.values())),
        "total_outliers": int(sum(v["outliers"]["count"] for v in series.values())),
        "n_trend_up": dirs.count("up"),
        "n_trend_down": dirs.count("down"),
        "n_intermittent": int(sum((v["zero_share"] or 0) > 0.3 for v in series.values())),
    }
