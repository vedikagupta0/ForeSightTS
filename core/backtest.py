"""core/backtest.py — which model is best on THIS data? Rolling-origin cross-validation.

The idea (and why it beats one train/test split)
------------------------------------------------
Pretend it is an earlier day (a "cutoff"): train on everything up to it, forecast the next `h` steps,
compare with what really happened. Slide the cutoff forward `n_windows` times and average. Every model
is judged on the SAME cutoffs, and a model never sees data after its cutoff, so there is no leakage.

    |------ train ------|-- h --|                      window 1
    |--------- train ---------|-- h --|                window 2
    |------------ train ------------|-- h --|          window 3   (the last one is also timed / profiled)

Cost profile (fit time, peak RAM, model size, parameters) is measured on the LAST window, which has the
most training data, so the numbers describe what a real production fit would cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from . import metrics, models

MIN_TRAIN = 12             # fewest observations a series may have before the first cutoff
TIE_TOLERANCE = 0.01       # MASE within 1% of the best counts as a tie (then the cheaper model wins)
RESOURCE_COLUMNS = ["fit_seconds", "predict_seconds", "peak_ram_mb", "size_kb", "n_params"]


@dataclass
class BacktestResult:
    cv: pd.DataFrame                  # [unique_id, ds, cutoff, y, yhat, model] — every test point of every model
    leaderboard: pd.DataFrame         # one row per model: accuracy + tier + resource cost, ranked by MASE
    h: int
    n_windows: int                    # may be lower than requested if the history is short
    cutoffs: list
    season_length: int                # the season length actually used (1 if the data is too short for seasons)
    failures: dict = field(default_factory=dict)         # model -> error message, for models that could not run
    dropped_series: list = field(default_factory=list)   # series too short to be tested


def _plan_windows(dates: pd.DatetimeIndex, h: int, n_windows: int, step: int, min_train: int) -> list:
    """Cutoff dates, oldest first. Window k tests the `h` dates after its cutoff; the last window ends at the
    last date of the data. If the history cannot fit `n_windows`, fewer are used."""
    last_cut_pos = len(dates) - h - 1
    cut_pos = [last_cut_pos - i * step for i in range(n_windows)]
    cut_pos = [p for p in cut_pos if p >= min_train - 1]
    if not cut_pos:
        raise ValueError(f"Not enough history: need at least {min_train + h} time steps for a {h}-step forecast, "
                         f"found {len(dates)}. Use a shorter horizon or more data.")
    return [dates[p] for p in reversed(cut_pos)]


def rolling_cv(df: pd.DataFrame, freq: str, season_length: int, names: Sequence[str], h: int,
               cutoffs: Sequence, progress: Optional[Callable[[int, int, str], None]] = None) -> tuple:
    """Run every model on every cutoff. Returns (cv frame, {model: ResourceStats}, {model: error}).

    A model that raises on any window is removed from the results entirely and reported in the error dict,
    so one broken model never stops the run and no model is ranked on fewer windows than the others.
    Forecast rows with no prediction (an ML model without enough lag history) are dropped.
    """
    all_dates = pd.DatetimeIndex(np.sort(df["ds"].unique()))
    frames, stats, errors = [], {}, {}
    total = len(cutoffs) * len(models.get_models(freq, season_length, names))
    done = 0
    for w, cutoff in enumerate(cutoffs):
        train = df[df["ds"] <= cutoff]
        test_dates = all_dates[all_dates > cutoff][:h]
        test = df[df["ds"].isin(test_dates)][["unique_id", "ds", "y"]]
        is_last = w == len(cutoffs) - 1
        for model in models.get_models(freq, season_length, names):
            done += 1
            if progress:
                progress(done, total, model.name)
            if model.name in errors:
                continue
            try:
                if is_last:                                   # time and measure the largest fit
                    fc, stats[model.name] = models.profile_model(model, train, h)
                else:
                    fc = model.fit(train).predict(h)
            except Exception as exc:                          # noqa: BLE001 - any model failure is reported, not fatal
                errors[model.name] = f"{type(exc).__name__}: {exc}"
                continue
            joined = fc[["unique_id", "ds", "yhat"]].merge(test, on=["unique_id", "ds"], how="inner")
            joined = joined.dropna(subset=["yhat"]).assign(cutoff=cutoff, model=model.name)
            frames.append(joined)
    if not frames:
        raise RuntimeError("No model produced a forecast: " + "; ".join(f"{k}: {v}" for k, v in errors.items()))
    cv = pd.concat(frames, ignore_index=True)
    cv = cv[~cv["model"].isin(errors)]
    return cv[["unique_id", "ds", "cutoff", "y", "yhat", "model"]], stats, errors


def run(df: pd.DataFrame, freq: str, season_length: int, h: int, n_windows: int = 3,
        names: Optional[Sequence[str]] = None, step: Optional[int] = None,
        progress: Optional[Callable[[int, int, str], None]] = None) -> BacktestResult:
    """Full backtest on a long frame [unique_id, ds, y] (already cleaned: regular dates, no gaps).

    names  : models to run (baselines are always added). None = models.DEFAULT_MODELS.
    step   : how far each cutoff moves; default = h, so test windows do not overlap.
    """
    if h < 1 or n_windows < 1:
        raise ValueError("Horizon and number of windows must be at least 1.")
    step = step or h
    dates = pd.DatetimeIndex(np.sort(df["ds"].unique()))
    min_train = max(MIN_TRAIN, 2 * season_length)
    cutoffs = _plan_windows(dates, h, n_windows, step, min_train)

    # series with too little data before the first cutoff cannot be tested; leave them out and say so
    n_before_first = df[df["ds"] <= cutoffs[0]].groupby("unique_id").size()
    keep = n_before_first[n_before_first >= min_train].index
    dropped = sorted(set(df["unique_id"].unique()) - set(keep))
    df = df[df["unique_id"].isin(keep)]
    if df.empty:
        raise ValueError("Every series is too short for this horizon / number of windows.")
    m = models.safe_season_length(season_length, int(n_before_first.loc[keep].min()))

    models.warm_up()                                          # so the first model is not charged for numba JIT
    cv, stats, errors = rolling_cv(df, freq, m, names if names is not None else models.DEFAULT_MODELS, h,
                                   cutoffs, progress)
    lb = metrics.leaderboard(cv, df, m)
    tier = {mod.name: mod.tier for mod in models.get_models(freq, m, names)}
    lb.insert(2, "tier", lb["model"].map(tier))
    cost = pd.DataFrame({k: vars(v) for k, v in stats.items()}).T.rename_axis("model").reset_index()
    lb = lb.merge(cost[["model"] + RESOURCE_COLUMNS], on="model", how="left")
    return BacktestResult(cv=cv, leaderboard=lb, h=h, n_windows=len(cutoffs), cutoffs=cutoffs, season_length=m,
                          failures=errors, dropped_series=dropped)


def pick_best(lb: pd.DataFrame, metric: str = "MASE") -> str:
    """The model with the lowest error. Models within 1% of the best count as tied, and among those the
    one that fits fastest wins: a simpler, cheaper model that is equally good is the better choice."""
    ok = lb[np.isfinite(lb[metric])]
    if ok.empty:
        raise ValueError("No model has a valid score.")
    tied = ok[ok[metric] <= ok[metric].min() * (1 + TIE_TOLERANCE)]
    return str(tied.sort_values(["fit_seconds", metric]).iloc[0]["model"])


def cost_frame(lb: pd.DataFrame) -> pd.DataFrame:
    """Data for the 'accuracy vs cost' chart: error on one axis, fit time on the other."""
    return lb[["model", "tier", "MASE", "fit_seconds", "peak_ram_mb", "size_kb", "n_params"]].copy()
