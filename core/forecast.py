"""core/forecast.py — the final forecast, the what-if scenario, and how far to trust it.

Three small jobs, all plain pandas:
  fit_predict      refit the chosen model on ALL history and forecast the future
  apply_scenario   "what if demand is 10% higher next month?"  (no retraining)
  confidence_label a rule-based High / Medium / Low with reasons (not a statistical guarantee)
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from . import models

BAND_COLUMNS = ["yhat", "lo80", "hi80", "lo95", "hi95"]


def fit_predict(df: pd.DataFrame, model_name: str, freq: str, season_length: int, h: int,
                levels: Sequence[int] = (80, 95)) -> pd.DataFrame:
    """Fit one model on the full history and forecast `h` steps.
    Returns [unique_id, ds, yhat, lo80, hi80, lo95, hi95]; the bands are the 80% / 95% prediction intervals."""
    m = models.safe_season_length(season_length, int(df.groupby("unique_id").size().min()))
    model = next((x for x in models.get_models(freq, m, [model_name]) if x.name == model_name), None)
    if model is None:
        raise ValueError(f"Model {model_name!r} is not available.")
    return model.fit(df).predict(h, levels)


def apply_scenario(fc: pd.DataFrame, pct: float, start=None, end=None) -> tuple:
    """Multiply the forecast and its bands by (1 + pct) for dates in [start, end] (inclusive; None = open end).

    pct is a fraction: 0.10 = +10%, -0.20 = -20%. This is arithmetic on the forecast, not a new model:
    it answers 'what would the numbers be IF this happened', and says nothing about how likely it is.
    Returns (scenario frame, summary dict). The input frame is not modified."""
    out = fc.copy()
    window = pd.Series(True, index=out.index)
    if start is not None:
        window &= out["ds"] >= pd.Timestamp(start)
    if end is not None:
        window &= out["ds"] <= pd.Timestamp(end)
    cols = [c for c in BAND_COLUMNS if c in out.columns]
    out.loc[window, cols] = out.loc[window, cols] * (1 + pct)
    base_total = float(fc.loc[window, "yhat"].sum())
    new_total = float(out.loc[window, "yhat"].sum())
    return out, {
        "pct": pct,
        "n_points_changed": int(window.sum()),
        "base_total": base_total,
        "scenario_total": new_total,
        "delta": new_total - base_total,
        "delta_pct": (new_total / base_total - 1) * 100 if base_total else float("nan"),
    }


def confidence_label(lb: pd.DataFrame, best_model: str, diag_summary: Optional[dict], n_obs: int,
                     season_length: int) -> tuple:
    """High / Medium / Low plus the reasons, from simple, visible rules. Each rule adds or removes a point:

      backtest error  : MASE < 0.8 (+2) | < 1.0 (+1) | otherwise (-1)   (1.0 = as good as 'same as last season')
      vs baselines    : beats every simple baseline (+1), or not (-1)
      history length  : >= 3 seasons (+1), < 2 seasons (-1)             (n_obs = median points per series)
      data quality    : many series with outliers (-1), mostly-zero / intermittent series (-1)

    Score >= 3 High, >= 1 Medium, else Low. It is a guide to how much to trust the number, not a probability."""
    row = lb.loc[lb["model"] == best_model].iloc[0]
    score, reasons = 0, []
    mase = row["MASE"]
    if mase < 0.8:
        score += 2
        reasons.append(f"Backtest error is low (MASE {mase:.2f}, well under 1).")
    elif mase < 1.0:
        score += 1
        reasons.append(f"Backtest error is moderate (MASE {mase:.2f}).")
    else:
        score -= 1
        reasons.append(f"Backtest error is high (MASE {mase:.2f}); it is no better than repeating last season.")
    if bool(row["beats_baseline"]):
        score += 1
        reasons.append("It beats all the simple baseline models.")
    else:
        score -= 1
        reasons.append("It does not beat the simple baselines, so extra model complexity is not paying off.")
    if n_obs >= 3 * season_length:
        score += 1
        reasons.append(f"There is enough history ({int(n_obs)} points per series).")
    elif n_obs < 2 * season_length:
        score -= 1
        reasons.append(f"History is short ({int(n_obs)} points per series) for a seasonal pattern.")
    if diag_summary:
        n = max(diag_summary.get("n_series_diagnosed", 0), 1)
        if diag_summary.get("n_with_outliers", 0) / n > 0.3:
            score -= 1
            reasons.append("Many series contain outliers, which makes forecasts less reliable.")
        if diag_summary.get("n_intermittent", 0) / n > 0.3:
            score -= 1
            reasons.append("Many series are mostly zeros (intermittent demand), which is hard to forecast.")
    label = "High" if score >= 3 else "Medium" if score >= 1 else "Low"
    return label, reasons
