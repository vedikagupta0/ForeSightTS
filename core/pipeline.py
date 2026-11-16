"""core/pipeline.py — one forecast job, start to finish, shared by the web app and the API.

    prepared dataset -> backtest all models -> pick the best -> diagnostics -> confidence -> final forecast -> save

Both app/streamlit_app.py and app/api.py call run_forecast_job, so the two front doors can never drift apart.
Expects a *prepared* dataset: the long table [unique_id, ds, y] saved after join, schema confirmation and
missing-value filling. Its `schema_json` must contain `freq` and `season_length` (dataclasses.asdict(Schema)).
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

from . import backtest, diagnostics, forecast, storage, store, workspace


def run_forecast_job(ws_id, user_id, dataset_id, horizon: int, n_windows: int = 3,
                     model_names: Optional[Sequence[str]] = None,
                     progress: Optional[Callable[[int, int, str], None]] = None) -> dict:
    """Run and save one job. Needs the 'editor' role. Returns a dict with run_id, best_model, confidence, reasons,
    the BacktestResult, the forecast, the diagnostics and the data used (everything a results page needs)."""
    workspace.require_role(ws_id, user_id, "editor")
    ds = store.get_dataset(dataset_id)
    if ds is None or ds.workspace_id != store.as_uuid(ws_id):
        raise LookupError("Dataset not found in this workspace.")
    if ds.kind != "prepared" or not ds.schema_json:
        raise ValueError("This is a raw file. Prepare it first (join, confirm columns, fill missing values).")

    long = storage.read(ds.storage_path)
    freq, season = ds.schema_json["freq"], int(ds.schema_json["season_length"])

    res = backtest.run(long, freq, season, horizon, n_windows, model_names, progress=progress)
    long = long[~long["unique_id"].isin(res.dropped_series)]       
    best = backtest.pick_best(res.leaderboard)
    diag = diagnostics.run(long, res.season_length)
    label, reasons = forecast.confidence_label(res.leaderboard, best, diag["summary"],
                                               int(long.groupby("unique_id").size().median()), res.season_length)
    fc = forecast.fit_predict(long, best, freq, res.season_length, horizon)

    config = {"models": list(res.leaderboard["model"]), "freq": freq, "season_length": res.season_length,
              "confidence": label, "reasons": reasons, "failures": res.failures, "dropped_series": res.dropped_series,
              "cutoffs": [str(c)[:10] for c in res.cutoffs]}
    run_id = store.save_run(ws_id, dataset_id, user_id, horizon, res.n_windows, config, res.leaderboard, best, fc)
    return {"run_id": run_id, "best_model": best, "confidence": label, "reasons": reasons, "result": res,
            "forecast": fc, "diagnostics": diag, "data": long}
